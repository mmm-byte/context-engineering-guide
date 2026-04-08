# Chapter 03: Context Selection — RAG (Retrieval-Augmented Generation)

> **What You'll Learn**
>
> - What RAG is and why it's the most powerful context engineering pattern available today
> - How to build a complete RAG pipeline from scratch — document loading, chunking, embedding, vector storage, retrieval, reranking, and injection
> - The differences between embedding models and when to choose each
> - How to pick the right vector database for your use case
> - Advanced RAG techniques: hybrid search, parent-child chunking, HyDE, and query decomposition
> - How to evaluate RAG quality so you know when your system is actually working
> - How to debug the most common RAG failures

---

If you've been paying attention to what separates decent LLM applications from genuinely useful ones, you've already noticed the pattern: the apps that work well give the model the right information at the right time. RAG — Retrieval-Augmented Generation — is the systematic answer to that problem.

Instead of hoping the model memorized your private docs during training (it didn't), RAG fetches the relevant pieces of information at query time and hands them directly to the model as context. It's the difference between asking a friend a question cold versus handing them the exact page of the manual that answers it.

This is the chapter that will change how you build LLM applications.

---

## What Is RAG, and Why Does It Matter?

RAG is a pattern where you retrieve relevant documents from an external knowledge base and inject them into the LLM's context window before generating a response.

The core insight is simple: **LLMs are great at reasoning over text. They're bad at remembering specific facts from your private data.** RAG gives them the text to reason over.

Without RAG, your LLM:
- Has no access to anything newer than its training cutoff
- Has no access to your proprietary documents, codebases, or databases
- Will confidently hallucinate answers to questions it can't actually answer
- Cannot cite sources or be verified

With RAG, your LLM:
- Can answer questions about any document you give it access to
- Grounds its answers in actual retrieved text
- Can be updated without retraining (just add docs to the knowledge base)
- Can cite the specific passage it used to generate the answer

This is why RAG is the #1 technique in production LLM applications. Not fine-tuning. Not prompt templates. RAG.

---

## The RAG Pipeline Architecture

Here's the full picture before we dig into each piece:

```
INDEXING PHASE (done once, offline)
────────────────────────────────────────────────────────────────
  Documents → [Chunker] → [Embedding Model] → [Vector Database]
────────────────────────────────────────────────────────────────

RETRIEVAL PHASE (done at query time)
────────────────────────────────────────────────────────────────────────────────
  User Query
      │
      ▼
  [Embed Query]        ← same embedding model used during indexing
      │
      ▼
  [Vector Search]      ← find top-K similar chunks in the database
      │
      ▼
  [Reranker]           ← reorder results by actual relevance (optional but valuable)
      │
      ▼
  [Context Assembly]   ← format retrieved chunks into a prompt
      │
      ▼
  [LLM]               ← generate final answer grounded in retrieved context
      │
      ▼
  Response
────────────────────────────────────────────────────────────────────────────────
```

Two phases. The indexing phase runs once (or when you add new documents). The retrieval phase runs on every user query.

Let's build each piece.

---

## Step 1: Document Loading and Chunking

### Why Chunking Matters

LLMs have context window limits. A 100-page PDF won't fit. But more importantly, even if it did fit, you don't want to stuff 100 pages into every query — that's expensive, slow, and noisy. You want to find the 3-5 relevant passages and inject those.

Chunking breaks your documents into pieces small enough to embed meaningfully and large enough to be useful when retrieved.

### The Three Main Chunking Strategies

**1. Fixed-size chunking** — Split on character or token count, with overlap.

```python
def fixed_size_chunk(text: str, chunk_size: int = 512, overlap: int = 64) -> list[str]:
    """
    Split text into fixed-size chunks with overlap.
    
    Overlap ensures that information near chunk boundaries doesn't
    get split and lost. Think of it as a sliding window.
    """
    chunks = []
    start = 0
    
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        
        # Don't add tiny trailing chunks
        if len(chunk) > overlap:
            chunks.append(chunk)
        
        # Move forward by chunk_size minus overlap
        start += chunk_size - overlap
    
    return chunks


# Example
text = "Your long document text here..." * 100
chunks = fixed_size_chunk(text, chunk_size=500, overlap=50)
print(f"Created {len(chunks)} chunks")
```

**Pros:** Simple, fast, predictable chunk sizes.
**Cons:** Cuts mid-sentence, mid-paragraph, mid-thought. Context bleeds across chunks.

**2. Recursive character splitting** — Try to split on natural boundaries (paragraphs, sentences, words) before falling back to characters.

```python
def recursive_split(
    text: str,
    chunk_size: int = 512,
    chunk_overlap: int = 64,
    separators: list[str] | None = None,
) -> list[str]:
    """
    Split text recursively on natural boundaries.
    
    Tries each separator in order. If a split produces chunks still too large,
    recurses with the next separator down the list.
    """
    if separators is None:
        separators = ["\n\n", "\n", ". ", " ", ""]
    
    separator = separators[0]
    remaining_separators = separators[1:]
    
    splits = text.split(separator) if separator else list(text)
    
    chunks = []
    current_chunk = ""
    
    for split in splits:
        # If adding this split would exceed chunk_size, save current and start new
        if len(current_chunk) + len(split) + len(separator) > chunk_size:
            if current_chunk:
                chunks.append(current_chunk.strip())
            
            # If a single split is too large, recurse with smaller separator
            if len(split) > chunk_size and remaining_separators:
                sub_chunks = recursive_split(
                    split, chunk_size, chunk_overlap, remaining_separators
                )
                chunks.extend(sub_chunks)
                current_chunk = ""
                continue
            
            # Start new chunk with overlap from end of previous
            if chunks and chunk_overlap > 0:
                current_chunk = chunks[-1][-chunk_overlap:] + separator + split
            else:
                current_chunk = split
        else:
            current_chunk += (separator if current_chunk else "") + split
    
    if current_chunk:
        chunks.append(current_chunk.strip())
    
    return [c for c in chunks if c]


# This is what LangChain's RecursiveCharacterTextSplitter does under the hood
text = """
First paragraph about topic A.

Second paragraph, still about topic A but a new angle.

Third paragraph introducing topic B.
"""
chunks = recursive_split(text, chunk_size=200, chunk_overlap=20)
for i, chunk in enumerate(chunks):
    print(f"Chunk {i}: {repr(chunk[:80])}...")
```

**Pros:** Respects document structure. Chunks align with paragraphs and sentences.
**Cons:** Chunk sizes vary. Can still split mid-sentence at lower separator levels.

**3. Semantic chunking** — Use embeddings to detect topic boundaries and split where meaning changes.

```python
import numpy as np
from sentence_transformers import SentenceTransformer

def semantic_chunk(
    text: str,
    model: SentenceTransformer,
    threshold: float = 0.7,
    min_chunk_size: int = 100,
) -> list[str]:
    """
    Split text at semantic boundaries detected by embedding similarity.
    
    When adjacent sentences have low cosine similarity, it's a signal
    that the topic has shifted — that's a good split point.
    """
    # Split into sentences first
    sentences = [s.strip() for s in text.replace("\n", " ").split(". ") if s.strip()]
    
    if len(sentences) <= 1:
        return sentences
    
    # Embed all sentences at once (efficient batching)
    embeddings = model.encode(sentences, batch_size=32, show_progress_bar=False)
    
    # Compute cosine similarity between adjacent sentences
    def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    
    similarities = [
        cosine_similarity(embeddings[i], embeddings[i + 1])
        for i in range(len(embeddings) - 1)
    ]
    
    # Split where similarity drops below threshold
    chunks = []
    current_chunk = [sentences[0]]
    
    for i, similarity in enumerate(similarities):
        if similarity < threshold and len(" ".join(current_chunk)) >= min_chunk_size:
            chunks.append(". ".join(current_chunk) + ".")
            current_chunk = [sentences[i + 1]]
        else:
            current_chunk.append(sentences[i + 1])
    
    if current_chunk:
        chunks.append(". ".join(current_chunk) + ".")
    
    return chunks


# Usage
model = SentenceTransformer("all-MiniLM-L6-v2")
text = "Your document text here."
chunks = semantic_chunk(text, model, threshold=0.75)
```

**Pros:** Chunks align with actual topic boundaries, not arbitrary character counts. Best retrieval quality.
**Cons:** Slower (requires embedding every sentence). Threshold tuning needed per domain.

### Which Strategy to Use?

| Use case | Recommended strategy |
|----------|---------------------|
| Quick prototype | Fixed-size |
| Most production apps | Recursive |
| High-quality knowledge bases | Semantic |
| Code files | Split on functions/classes |
| Markdown docs | Split on `##`/`###` headers |

---

## Step 2: Generating Embeddings

Embeddings are dense numerical vectors that capture the *meaning* of text. Two pieces of text with similar meaning will have vectors that are close together in high-dimensional space. That's how semantic search works.

### Embeddings Explained Simply

Imagine a map where every word or sentence is plotted as a point. "Dog" and "puppy" are close together. "Dog" and "automobile" are far apart. "Machine learning" and "neural networks" are nearby. Embedding models learn these positions from huge amounts of text.

When you search for "What is the capital of France?", the embedding is similar to the embedding of "Paris is the capital of France" — even though they don't share many words.

### Embedding Model Options

```python
# Option 1: OpenAI embeddings (best quality, requires API key, costs money)
from openai import OpenAI

client = OpenAI()

def embed_openai(texts: list[str]) -> list[list[float]]:
    """
    Generate embeddings using OpenAI's text-embedding-3-small.
    
    Returns 1536-dimensional vectors. Excellent quality.
    Cost: ~$0.02 per 1M tokens.
    """
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=texts,
    )
    return [item.embedding for item in response.data]


# Option 2: Sentence Transformers (free, runs locally, great quality)
from sentence_transformers import SentenceTransformer

def embed_local(texts: list[str], model_name: str = "all-MiniLM-L6-v2") -> list[list[float]]:
    """
    Generate embeddings using a local sentence-transformers model.
    
    all-MiniLM-L6-v2: Fast, 384 dimensions, excellent for most tasks.
    all-mpnet-base-v2: Slower, better quality, 768 dimensions.
    BAAI/bge-large-en-v1.5: State-of-the-art, 1024 dimensions.
    """
    model = SentenceTransformer(model_name)
    embeddings = model.encode(texts, batch_size=32, show_progress_bar=True)
    return embeddings.tolist()


# Option 3: Ollama (free, local, requires Ollama running)
import httpx

def embed_ollama(texts: list[str], model: str = "nomic-embed-text") -> list[list[float]]:
    """
    Generate embeddings via Ollama (local inference).
    
    Requires: ollama serve (running in background)
    Models: nomic-embed-text (768d), mxbai-embed-large (1024d)
    """
    embeddings = []
    for text in texts:
        response = httpx.post(
            "http://localhost:11434/api/embeddings",
            json={"model": model, "prompt": text},
        )
        embeddings.append(response.json()["embedding"])
    return embeddings
```

### Embedding Model Comparison

| Model | Dimensions | Quality | Speed | Cost | Best For |
|-------|-----------|---------|-------|------|----------|
| `text-embedding-3-small` | 1536 | Excellent | Fast (API) | $0.02/1M tokens | Production apps |
| `text-embedding-3-large` | 3072 | Best | Fast (API) | $0.13/1M tokens | High-stakes retrieval |
| `all-MiniLM-L6-v2` | 384 | Good | Very fast | Free | Prototyping, low latency |
| `BAAI/bge-large-en-v1.5` | 1024 | Excellent | Medium | Free | Local production |
| `nomic-embed-text` | 768 | Very good | Fast | Free (local) | Privacy-sensitive apps |

**One critical rule:** Always use the same embedding model for indexing and querying. Mixing models produces garbage results.

---

## Step 3: Storing in a Vector Database

Vector databases are specialized data stores that let you search by semantic similarity — not just exact matches.

### Vector Database Comparison

| Database | Best For | Pros | Cons | Hosting |
|----------|---------|------|------|---------|
| **ChromaDB** | Prototyping, local dev | Zero config, in-memory or persistent, great Python API | Not built for scale | Self-hosted |
| **FAISS** | On-prem, batch processing | Blazing fast, built by Meta, no server needed | No metadata filtering, no persistence built-in | Library (no server) |
| **Pinecone** | Production at scale | Fully managed, great query performance, filtering | Costs money, data leaves your infra | Cloud (managed) |
| **Weaviate** | Complex schema + vectors | GraphQL API, hybrid search built-in, metadata-rich | More complex setup | Self-hosted or cloud |
| **Qdrant** | Production self-hosted | Rust-based (fast), rich filtering, good Py client | Newer, smaller community | Self-hosted or cloud |
| **pgvector** | Already using PostgreSQL | No new infra, SQL + vectors together | Slower than dedicated DBs for large scale | Your Postgres |

For this chapter, we'll use ChromaDB because it requires zero setup and the API is clean.

```python
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

# Initialize ChromaDB (in-memory for prototyping, persistent for production)
client = chromadb.Client()  # in-memory
# client = chromadb.PersistentClient(path="./chroma_db")  # persistent

# Create a collection (like a table in SQL, or an index in Elasticsearch)
embedding_fn = SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")

collection = client.create_collection(
    name="my_documents",
    embedding_function=embedding_fn,
    metadata={"hnsw:space": "cosine"},  # use cosine similarity
)

# Add documents — ChromaDB handles embedding automatically
def add_documents(
    collection: chromadb.Collection,
    chunks: list[str],
    source_file: str,
) -> None:
    """Add document chunks to the vector store."""
    collection.add(
        documents=chunks,
        ids=[f"{source_file}_{i}" for i in range(len(chunks))],
        metadatas=[
            {"source": source_file, "chunk_index": i, "chunk_size": len(chunk)}
            for i, chunk in enumerate(chunks)
        ],
    )
    print(f"Added {len(chunks)} chunks from '{source_file}'")


# Example: Index a directory of text files
import os

def index_directory(collection: chromadb.Collection, directory: str) -> None:
    """Recursively index all .txt and .md files in a directory."""
    for root, _, files in os.walk(directory):
        for filename in files:
            if filename.endswith((".txt", ".md")):
                filepath = os.path.join(root, filename)
                with open(filepath, "r", encoding="utf-8") as f:
                    text = f.read()
                
                chunks = recursive_split(text, chunk_size=512, chunk_overlap=64)
                add_documents(collection, chunks, filepath)
```

---

## Step 4: Retrieval with Similarity Search

```python
def retrieve(
    collection: chromadb.Collection,
    query: str,
    top_k: int = 5,
    filter_metadata: dict | None = None,
) -> list[dict]:
    """
    Retrieve the top-K most relevant chunks for a query.
    
    Args:
        query: The user's question or search query
        top_k: How many results to return (typically 3-10)
        filter_metadata: Optional ChromaDB metadata filter
                         e.g., {"source": "docs/api.md"}
    
    Returns:
        List of dicts with 'document', 'metadata', and 'distance'
    """
    results = collection.query(
        query_texts=[query],
        n_results=top_k,
        where=filter_metadata,
        include=["documents", "metadatas", "distances"],
    )
    
    # Flatten results (ChromaDB wraps everything in an extra list)
    chunks = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        chunks.append({
            "document": doc,
            "metadata": meta,
            "distance": dist,
            "similarity": 1 - dist,  # convert distance to similarity score
        })
    
    return chunks


# Usage
results = retrieve(collection, "How do I authenticate with the API?", top_k=5)
for r in results:
    print(f"[{r['similarity']:.3f}] {r['metadata']['source']}")
    print(f"  {r['document'][:100]}...")
    print()
```

### Understanding Similarity Scores

Cosine similarity runs from -1 to 1 (or 0 to 1 for normalized vectors). In practice:

| Similarity | Interpretation |
|-----------|----------------|
| > 0.9 | Near-identical text |
| 0.75 – 0.90 | Highly relevant |
| 0.60 – 0.75 | Probably relevant |
| 0.45 – 0.60 | Tangentially related |
| < 0.45 | Likely noise — consider filtering |

Set a minimum similarity threshold to avoid injecting irrelevant context:

```python
def retrieve_with_threshold(
    collection: chromadb.Collection,
    query: str,
    top_k: int = 5,
    min_similarity: float = 0.6,
) -> list[dict]:
    """Retrieve chunks above a minimum similarity threshold."""
    results = retrieve(collection, query, top_k=top_k * 2)  # fetch extra to filter
    return [r for r in results if r["similarity"] >= min_similarity][:top_k]
```

---

## Step 5: Reranking Results for Relevance

Here's a dirty secret: vector similarity is a good *first pass*, but it's not perfect. It captures semantic similarity, but not always relevance to the specific question.

A **reranker** is a second model that reads the query and each candidate chunk together and scores their relevance as a pair. It's slower but significantly more accurate.

```python
from sentence_transformers import CrossEncoder

class Reranker:
    """
    Cross-encoder reranker for RAG pipelines.
    
    Unlike bi-encoders (which embed query and docs separately),
    cross-encoders process them together — this lets them model
    the relationship between query and document directly.
    """
    
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model = CrossEncoder(model_name)
    
    def rerank(
        self,
        query: str,
        chunks: list[dict],
        top_k: int = 3,
    ) -> list[dict]:
        """
        Rerank retrieved chunks by relevance to the query.
        
        Workflow:
        1. Vector search returns top-20 candidates (broad recall)
        2. Reranker scores each candidate against the query
        3. Return top-3 by reranker score (high precision)
        """
        if not chunks:
            return []
        
        # Score all (query, document) pairs
        pairs = [(query, chunk["document"]) for chunk in chunks]
        scores = self.model.predict(pairs)
        
        # Attach scores and sort
        for chunk, score in zip(chunks, scores):
            chunk["rerank_score"] = float(score)
        
        return sorted(chunks, key=lambda x: x["rerank_score"], reverse=True)[:top_k]


# Usage pattern: retrieve many, rerank to few
reranker = Reranker()

# Step 1: Broad retrieval (high recall)
candidates = retrieve(collection, query, top_k=20)

# Step 2: Precise reranking (high precision)
top_chunks = reranker.rerank(query, candidates, top_k=3)
```

The typical pattern is **retrieve 10-20 candidates, rerank to 3-5**. The vector search is fast (milliseconds). The reranker is slower but runs on only a handful of candidates.

---

## Step 6: Injecting into LLM Context

Now we assemble the retrieved chunks into a prompt that grounds the model's answer.

```python
from openai import OpenAI

client = OpenAI()

def build_rag_prompt(query: str, chunks: list[dict]) -> list[dict]:
    """
    Build a RAG prompt from retrieved chunks.
    
    The prompt structure matters enormously:
    - Put context before the question (model reads top-down)
    - Label each source so the model can cite them
    - Give explicit instructions on how to use the context
    """
    # Format retrieved chunks with source labels
    context_parts = []
    for i, chunk in enumerate(chunks, 1):
        source = chunk["metadata"].get("source", "unknown")
        context_parts.append(f"[Source {i}: {source}]\n{chunk['document']}")
    
    context = "\n\n---\n\n".join(context_parts)
    
    system_prompt = """You are a helpful assistant that answers questions based on the provided context.

Rules:
- Answer based ONLY on the context below. Do not use prior knowledge.
- If the context doesn't contain enough information to answer, say so clearly.
- Cite the source numbers (e.g., [Source 1]) when referencing specific information.
- Be concise and direct."""
    
    user_message = f"""Context:
{context}

---

Question: {query}"""
    
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_message},
    ]


def rag_query(
    collection: chromadb.Collection,
    reranker: Reranker,
    query: str,
    model: str = "gpt-4o-mini",
) -> dict:
    """
    Full RAG pipeline: retrieve → rerank → generate.
    
    Returns the answer and the source chunks used.
    """
    # Retrieve and rerank
    candidates = retrieve(collection, query, top_k=15)
    top_chunks = reranker.rerank(query, candidates, top_k=4)
    
    if not top_chunks:
        return {
            "answer": "I couldn't find relevant information to answer this question.",
            "sources": [],
        }
    
    # Generate answer
    messages = build_rag_prompt(query, top_chunks)
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.1,  # low temperature for factual Q&A
    )
    
    return {
        "answer": response.choices[0].message.content,
        "sources": [c["metadata"]["source"] for c in top_chunks],
        "chunks_used": top_chunks,
    }
```

---

## Advanced RAG Patterns

The basic pipeline above handles most cases. Here are the advanced techniques for when you need more.

### Hybrid Search: Combining Vector + Keyword Search

Vector search excels at semantic similarity. But it can miss exact matches — product names, error codes, proper nouns. BM25 (classic keyword search) is great at exact matches but misses synonyms.

Hybrid search combines both.

```python
from rank_bm25 import BM25Okapi
import numpy as np

class HybridRetriever:
    """
    Combines vector search (semantic) with BM25 (keyword) retrieval.
    
    Uses Reciprocal Rank Fusion to merge ranked lists without
    needing to normalize scores across different scales.
    """
    
    def __init__(self, chunks: list[str], collection: chromadb.Collection):
        self.chunks = chunks
        self.collection = collection
        
        # Build BM25 index
        tokenized = [chunk.lower().split() for chunk in chunks]
        self.bm25 = BM25Okapi(tokenized)
    
    def _reciprocal_rank_fusion(
        self,
        rankings: list[list[int]],
        k: int = 60,
    ) -> list[tuple[int, float]]:
        """
        Merge multiple ranked lists using RRF.
        
        RRF score = sum(1 / (k + rank_position)) across all rankings.
        k=60 is the standard constant that prevents top-ranked docs
        from dominating too heavily.
        """
        scores: dict[int, float] = {}
        for ranking in rankings:
            for rank, doc_id in enumerate(ranking):
                scores[doc_id] = scores.get(doc_id, 0) + 1 / (k + rank + 1)
        
        return sorted(scores.items(), key=lambda x: x[1], reverse=True)
    
    def retrieve(self, query: str, top_k: int = 10) -> list[dict]:
        """Retrieve using both vector search and BM25, then fuse."""
        
        # Vector search — get indices of top results
        vector_results = self.collection.query(
            query_texts=[query],
            n_results=top_k * 2,
            include=["documents", "metadatas", "ids"],
        )
        # Map document IDs back to chunk indices
        vector_ranking = [
            int(id_.split("_")[-1]) for id_ in vector_results["ids"][0]
        ]
        
        # BM25 search
        bm25_scores = self.bm25.get_scores(query.lower().split())
        bm25_ranking = np.argsort(bm25_scores)[::-1][: top_k * 2].tolist()
        
        # Fuse rankings
        fused = self._reciprocal_rank_fusion([vector_ranking, bm25_ranking])
        
        # Build result list
        results = []
        for idx, score in fused[:top_k]:
            results.append({
                "document": self.chunks[idx],
                "hybrid_score": score,
                "chunk_index": idx,
            })
        
        return results
```

Hybrid search typically improves recall by 10-20% over pure vector search, especially for technical documentation with specific terminology.

### Parent-Child Chunking

The tension in chunking: small chunks embed better (focused meaning), but large chunks provide better reading context to the LLM.

Parent-child chunking resolves this: embed small child chunks for retrieval, but inject the larger parent chunk into the LLM context.

```python
class ParentChildChunker:
    """
    Two-level chunking strategy:
    - Parent chunks (large): what gets injected into LLM context
    - Child chunks (small): what gets embedded and searched
    
    Each child knows its parent, so we can retrieve child → inject parent.
    """
    
    def __init__(
        self,
        parent_size: int = 1024,
        child_size: int = 256,
        overlap: int = 32,
    ):
        self.parent_size = parent_size
        self.child_size = child_size
        self.overlap = overlap
    
    def chunk(self, text: str, source: str) -> tuple[list[dict], list[dict]]:
        """
        Returns (parent_chunks, child_chunks).
        Each child_chunk has a 'parent_id' linking it to its parent.
        """
        # Create parent chunks
        parents = []
        start = 0
        parent_idx = 0
        while start < len(text):
            end = start + self.parent_size
            parents.append({
                "id": f"{source}_parent_{parent_idx}",
                "document": text[start:end],
                "metadata": {"source": source, "type": "parent"},
            })
            start += self.parent_size  # parents don't overlap
            parent_idx += 1
        
        # Create child chunks that reference their parent
        children = []
        child_idx = 0
        for parent in parents:
            parent_text = parent["document"]
            child_start = 0
            while child_start < len(parent_text):
                child_end = child_start + self.child_size
                child_text = parent_text[child_start:child_end]
                if len(child_text) > self.overlap:
                    children.append({
                        "id": f"{source}_child_{child_idx}",
                        "document": child_text,
                        "metadata": {
                            "source": source,
                            "type": "child",
                            "parent_id": parent["id"],
                        },
                    })
                    child_idx += 1
                child_start += self.child_size - self.overlap
        
        return parents, children
    
    def index(
        self,
        collection: chromadb.Collection,
        text: str,
        source: str,
    ) -> dict[str, dict]:
        """Index children in vector DB, store parents in memory."""
        parents, children = self.chunk(text, source)
        
        # Store parent lookup
        parent_store = {p["id"]: p for p in parents}
        
        # Index only child chunks in vector DB (small = better embeddings)
        collection.add(
            documents=[c["document"] for c in children],
            ids=[c["id"] for c in children],
            metadatas=[c["metadata"] for c in children],
        )
        
        return parent_store
    
    def retrieve_with_parents(
        self,
        collection: chromadb.Collection,
        parent_store: dict[str, dict],
        query: str,
        top_k: int = 3,
    ) -> list[dict]:
        """Search by child, return deduplicated parent chunks."""
        results = collection.query(
            query_texts=[query],
            n_results=top_k * 3,  # fetch more children, dedup by parent
            where={"type": "child"},
            include=["documents", "metadatas", "distances"],
        )
        
        seen_parents = set()
        parent_chunks = []
        
        for meta in results["metadatas"][0]:
            parent_id = meta["parent_id"]
            if parent_id not in seen_parents:
                seen_parents.add(parent_id)
                parent_chunks.append(parent_store[parent_id])
                if len(parent_chunks) >= top_k:
                    break
        
        return parent_chunks
```

### Query Expansion and Decomposition

Sometimes a user's query is too short, too vague, or multi-part. Query expansion generates additional search terms or sub-queries to improve recall.

```python
def expand_query(query: str, model: str = "gpt-4o-mini") -> list[str]:
    """
    Generate multiple search queries from a single user query.
    
    Useful when the user's query might not match the exact language
    used in your documents. Generates paraphrases and related angles.
    """
    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": """You are a search query optimizer.
Given a question, generate 3-4 different search queries that would help find relevant information.
Output ONLY the queries, one per line. No explanations.""",
            },
            {"role": "user", "content": f"Original query: {query}"},
        ],
        temperature=0.7,
    )
    
    queries = response.choices[0].message.content.strip().split("\n")
    queries = [q.strip() for q in queries if q.strip()]
    return [query] + queries  # include original


def decompose_query(query: str, model: str = "gpt-4o-mini") -> list[str]:
    """
    Break a complex, multi-part query into focused sub-queries.
    
    "Compare the authentication methods and rate limits of the GitHub
    and GitLab APIs" → two separate retrievals → better results.
    """
    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": """Break down the query into simple, focused sub-questions.
If the query is already simple, return it as-is.
Output ONLY the sub-questions, one per line.""",
            },
            {"role": "user", "content": query},
        ],
        temperature=0.3,
    )
    
    sub_queries = response.choices[0].message.content.strip().split("\n")
    return [q.strip() for q in sub_queries if q.strip()]


def retrieve_with_expansion(
    collection: chromadb.Collection,
    query: str,
    top_k: int = 5,
) -> list[dict]:
    """Retrieve using multiple expanded queries, deduplicate results."""
    queries = expand_query(query)
    
    seen_ids = set()
    all_results = []
    
    for q in queries:
        results = retrieve(collection, q, top_k=top_k)
        for r in results:
            chunk_id = r["metadata"].get("chunk_index")
            if chunk_id not in seen_ids:
                seen_ids.add(chunk_id)
                all_results.append(r)
    
    # Sort by similarity score and return top_k unique results
    return sorted(all_results, key=lambda x: x["similarity"], reverse=True)[:top_k]
```

### Hypothetical Document Embeddings (HyDE)

HyDE is a clever trick: instead of embedding the query directly, ask the LLM to generate a *hypothetical answer*, then embed that. The idea is that a hypothetical answer looks more like actual document text than a question does.

```python
def hyde_retrieve(
    collection: chromadb.Collection,
    query: str,
    top_k: int = 5,
    model: str = "gpt-4o-mini",
) -> list[dict]:
    """
    Hypothetical Document Embedding retrieval.
    
    Instead of: embed("What is RAG?") → search
    We do: generate hypothetical answer → embed(hypothetical_answer) → search
    
    Works because hypothetical answers share vocabulary and style
    with real documents in your knowledge base.
    """
    # Step 1: Generate a hypothetical answer
    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": """Write a detailed paragraph that would answer the following question.
Write as if you are a documentation page that directly addresses this topic.
Do not say you don't know — write the most plausible answer.""",
            },
            {"role": "user", "content": query},
        ],
        temperature=0.7,
        max_tokens=256,
    )
    
    hypothetical_doc = response.choices[0].message.content
    
    # Step 2: Search using the hypothetical document as the query
    # (embedding the answer, not the question)
    results = retrieve(collection, hypothetical_doc, top_k=top_k)
    
    return results


# HyDE works especially well for:
# - Short, ambiguous queries
# - Domain-specific jargon the query might not contain
# - Questions where the document language is very different from query language
```

---

## Evaluating RAG Quality

Building a RAG pipeline is one thing. Knowing if it actually works is another. Here are the metrics that matter.

### The Core RAG Metrics

**Retrieval metrics** (is the right content being retrieved?):

```python
def retrieval_precision_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int,
) -> float:
    """
    Precision@K: of the top-K retrieved chunks, what fraction is relevant?
    
    High precision = few irrelevant chunks injected into context.
    Low precision = context is polluted with irrelevant information.
    """
    top_k = retrieved_ids[:k]
    relevant_retrieved = sum(1 for id_ in top_k if id_ in relevant_ids)
    return relevant_retrieved / k


def retrieval_recall_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int,
) -> float:
    """
    Recall@K: of all relevant chunks, what fraction did we retrieve?
    
    High recall = we're not missing important information.
    Low recall = we're leaving relevant context on the table.
    """
    top_k = retrieved_ids[:k]
    relevant_retrieved = sum(1 for id_ in top_k if id_ in relevant_ids)
    return relevant_retrieved / max(len(relevant_ids), 1)


def mean_reciprocal_rank(
    retrieved_ids: list[str],
    relevant_ids: set[str],
) -> float:
    """
    MRR: where does the first relevant result appear?
    
    MRR=1.0 → first result is always relevant
    MRR=0.5 → first relevant result is at rank 2 on average
    """
    for rank, id_ in enumerate(retrieved_ids, 1):
        if id_ in relevant_ids:
            return 1 / rank
    return 0.0
```

**Generation metrics** (is the answer faithful to the retrieved context?):

```python
def faithfulness_score(
    answer: str,
    context_chunks: list[str],
    model: str = "gpt-4o-mini",
) -> float:
    """
    Ask an LLM to judge whether the answer is grounded in the context.
    
    This is a simple implementation of a metric that tools like RAGAS
    compute more rigorously. Score ranges from 0 (hallucinated) to 1 (faithful).
    """
    context = "\n---\n".join(context_chunks)
    
    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": """You are evaluating whether an answer is faithful to a given context.
Rate faithfulness from 0 to 10:
- 10: Every claim in the answer is directly supported by the context
- 5:  Most claims are supported, minor unsupported details
- 0:  Answer contains claims not found in or contradicted by context

Respond with ONLY a number from 0 to 10.""",
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nAnswer:\n{answer}",
            },
        ],
        temperature=0,
    )
    
    try:
        score = float(response.choices[0].message.content.strip())
        return score / 10
    except ValueError:
        return 0.0


def answer_relevance_score(
    question: str,
    answer: str,
    model: str = "gpt-4o-mini",
) -> float:
    """Does the answer actually address the question that was asked?"""
    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": """Rate how well the answer addresses the question, from 0 to 10.
10: Directly and completely answers the question
5:  Partially answers or addresses adjacent topic
0:  Does not answer the question
Respond with ONLY a number.""",
            },
            {
                "role": "user",
                "content": f"Question: {question}\n\nAnswer: {answer}",
            },
        ],
        temperature=0,
    )
    
    try:
        return float(response.choices[0].message.content.strip()) / 10
    except ValueError:
        return 0.0
```

---

## Complete Working Example: Chat with Your Docs

Let's put everything together into a working "chat with your docs" system.

```python
"""
chat_with_docs.py — A complete RAG system for chatting with a document collection.

Usage:
    python chat_with_docs.py --docs ./my_docs --query "How do I reset my password?"

Requirements:
    pip install chromadb sentence-transformers openai rank-bm25
"""

import os
import argparse
from pathlib import Path
from dataclasses import dataclass, field

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from sentence_transformers import CrossEncoder
from openai import OpenAI


@dataclass
class RAGConfig:
    chunk_size: int = 512
    chunk_overlap: int = 64
    top_k_retrieve: int = 15
    top_k_rerank: int = 4
    min_similarity: float = 0.5
    embedding_model: str = "all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    llm_model: str = "gpt-4o-mini"
    temperature: float = 0.1


@dataclass
class RetrievedContext:
    chunks: list[dict] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)


class DocChatSystem:
    """
    A complete RAG system with:
    - Recursive chunking
    - Local embeddings (no API cost for indexing)
    - ChromaDB vector store
    - Cross-encoder reranking
    - OpenAI for generation
    - Conversation history (last 6 turns)
    """
    
    def __init__(self, config: RAGConfig | None = None):
        self.config = config or RAGConfig()
        self.client = OpenAI()
        self.conversation_history: list[dict] = []
        
        # Initialize embedding function
        self.embedding_fn = SentenceTransformerEmbeddingFunction(
            model_name=self.config.embedding_model
        )
        
        # Initialize ChromaDB
        self.chroma = chromadb.Client()
        self.collection = self.chroma.create_collection(
            name="documents",
            embedding_function=self.embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )
        
        # Initialize reranker
        self.reranker = CrossEncoder(self.config.reranker_model)
        
        print(f"RAG system initialized.")
        print(f"  Embedding model: {self.config.embedding_model}")
        print(f"  Reranker: {self.config.reranker_model}")
        print(f"  LLM: {self.config.llm_model}")
    
    def _split_text(self, text: str) -> list[str]:
        """Recursive character splitting."""
        separators = ["\n\n", "\n", ". ", " ", ""]
        
        def split(text: str, seps: list[str]) -> list[str]:
            if not seps or len(text) <= self.config.chunk_size:
                return [text] if text.strip() else []
            
            sep, rest_seps = seps[0], seps[1:]
            parts = text.split(sep)
            chunks, current = [], ""
            
            for part in parts:
                candidate = current + (sep if current else "") + part
                if len(candidate) <= self.config.chunk_size:
                    current = candidate
                else:
                    if current:
                        chunks.append(current)
                    if len(part) > self.config.chunk_size:
                        chunks.extend(split(part, rest_seps))
                        current = ""
                    else:
                        overlap = current[-self.config.chunk_overlap:] if current else ""
                        current = overlap + (sep if overlap else "") + part
            
            if current:
                chunks.append(current)
            return chunks
        
        return [c.strip() for c in split(text, separators) if c.strip()]
    
    def index_file(self, filepath: str) -> int:
        """Index a single file. Returns number of chunks added."""
        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {filepath}")
        
        text = path.read_text(encoding="utf-8", errors="ignore")
        chunks = self._split_text(text)
        
        if not chunks:
            return 0
        
        # Check for duplicate IDs
        existing = set()
        try:
            existing_results = self.collection.get(include=[])
            existing = set(existing_results["ids"])
        except Exception:
            pass
        
        new_chunks = []
        new_ids = []
        new_metadatas = []
        
        for i, chunk in enumerate(chunks):
            chunk_id = f"{path.name}_{i}"
            if chunk_id not in existing:
                new_chunks.append(chunk)
                new_ids.append(chunk_id)
                new_metadatas.append({
                    "source": str(filepath),
                    "filename": path.name,
                    "chunk_index": i,
                })
        
        if new_chunks:
            self.collection.add(
                documents=new_chunks,
                ids=new_ids,
                metadatas=new_metadatas,
            )
        
        return len(new_chunks)
    
    def index_directory(self, directory: str, extensions: tuple = (".txt", ".md")) -> int:
        """Index all matching files in a directory."""
        total = 0
        for path in Path(directory).rglob("*"):
            if path.suffix in extensions:
                n = self.index_file(str(path))
                print(f"  Indexed {path.name}: {n} chunks")
                total += n
        print(f"\nTotal: {total} chunks indexed")
        return total
    
    def _retrieve_and_rerank(self, query: str) -> RetrievedContext:
        """Core retrieval logic: vector search + reranking."""
        # Vector search
        results = self.collection.query(
            query_texts=[query],
            n_results=self.config.top_k_retrieve,
            include=["documents", "metadatas", "distances"],
        )
        
        candidates = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            similarity = 1 - dist
            if similarity >= self.config.min_similarity:
                candidates.append({"document": doc, "metadata": meta, "similarity": similarity})
        
        if not candidates:
            return RetrievedContext()
        
        # Rerank
        pairs = [(query, c["document"]) for c in candidates]
        scores = self.reranker.predict(pairs)
        
        for candidate, score in zip(candidates, scores):
            candidate["rerank_score"] = float(score)
        
        top_chunks = sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)
        top_chunks = top_chunks[: self.config.top_k_rerank]
        
        sources = list({c["metadata"]["source"] for c in top_chunks})
        return RetrievedContext(chunks=top_chunks, sources=sources)
    
    def ask(self, question: str, verbose: bool = False) -> str:
        """
        Ask a question. Retrieves relevant context and generates an answer.
        Maintains conversation history for follow-up questions.
        """
        # Retrieve context
        context = self._retrieve_and_rerank(question)
        
        if verbose and context.chunks:
            print(f"\n[Retrieved {len(context.chunks)} chunks from: {context.sources}]")
        
        # Build context string
        if context.chunks:
            context_parts = []
            for i, chunk in enumerate(context.chunks, 1):
                source = chunk["metadata"]["filename"]
                context_parts.append(f"[{i}] {source}:\n{chunk['document']}")
            context_str = "\n\n".join(context_parts)
        else:
            context_str = "(No relevant context found)"
        
        # System prompt
        system = """You are a helpful assistant that answers questions based on provided documentation.
        
- Base your answer on the numbered context blocks below
- Cite sources using [1], [2] etc. when referencing specific information  
- If context doesn't contain the answer, say so rather than guessing
- For follow-up questions, use both context and conversation history"""
        
        # Build messages: system + conversation history + new question with context
        messages = [{"role": "system", "content": system}]
        messages.extend(self.conversation_history[-6:])  # last 3 turns
        messages.append({
            "role": "user",
            "content": f"Context:\n{context_str}\n\nQuestion: {question}",
        })
        
        # Generate answer
        response = self.client.chat.completions.create(
            model=self.config.llm_model,
            messages=messages,
            temperature=self.config.temperature,
        )
        answer = response.choices[0].message.content
        
        # Update conversation history (store without context to save tokens)
        self.conversation_history.extend([
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ])
        
        return answer


def main():
    parser = argparse.ArgumentParser(description="Chat with your documents using RAG")
    parser.add_argument("--docs", required=True, help="Directory of documents to index")
    parser.add_argument("--query", help="Single query (non-interactive mode)")
    args = parser.parse_args()
    
    system = DocChatSystem()
    
    print(f"\nIndexing documents from '{args.docs}'...")
    system.index_directory(args.docs)
    
    if args.query:
        # Single query mode
        answer = system.ask(args.query, verbose=True)
        print(f"\nAnswer:\n{answer}")
    else:
        # Interactive chat mode
        print("\nReady! Ask questions about your documents (Ctrl+C to quit)\n")
        while True:
            try:
                question = input("You: ").strip()
                if not question:
                    continue
                answer = system.ask(question, verbose=True)
                print(f"\nAssistant: {answer}\n")
            except KeyboardInterrupt:
                print("\nGoodbye!")
                break


if __name__ == "__main__":
    main()
```

---

## Common RAG Failures and How to Debug Them

### Failure 1: Retrieval returns wrong chunks

**Symptoms:** The answer is off-topic or uses wrong information.

**Diagnosis:**
```python
# Print retrieved chunks to see what's actually being retrieved
results = retrieve(collection, query, top_k=5)
for i, r in enumerate(results):
    print(f"\n--- Chunk {i+1} (similarity={r['similarity']:.3f}) ---")
    print(r['document'])
```

**Fixes:**
- Your chunks are too large — try smaller chunk sizes (256-400 tokens)
- Your chunks are too small — try larger chunk sizes or parent-child chunking
- Similarity threshold too low — increase `min_similarity`
- Wrong embedding model — try a better model
- Add hybrid search to catch keyword-specific queries

### Failure 2: Answer ignores retrieved context

**Symptoms:** Model answers from its own knowledge, ignoring retrieved text.

**Fix:** Strengthen the system prompt. Make it explicit:
```python
system = """You MUST answer based ONLY on the provided context.
If the context does not contain sufficient information, your response should be:
'Based on the provided documentation, I cannot find information about [topic].'
Do not use your training knowledge. Do not make assumptions."""
```

### Failure 3: Chunking splits critical information across chunks

**Symptoms:** Questions about relationships between things (e.g., "What are the side effects of X?") fail because the answer spans two chunks.

**Fixes:**
- Use semantic chunking to detect natural boundaries
- Use parent-child chunking and inject parent chunks
- Increase chunk overlap
- Increase `top_k` retrieval to catch both adjacent chunks

### Failure 4: Slow retrieval

**Symptoms:** Queries take several seconds.

**Fixes:**
- Move from ChromaDB to FAISS for pure vector search speed
- Reduce embedding dimensions (use a smaller model)
- Pre-compute and cache embeddings for common queries
- Use approximate nearest neighbor search (HNSW, IVF)

### Failure 5: Good retrieval, bad generation

**Symptoms:** Retrieved chunks are correct but the answer is still wrong.

**Fixes:**
- Use a more capable LLM for generation
- Lower the temperature (try `temperature=0`)
- Add few-shot examples to the system prompt
- Add explicit instructions about answer format

---

## Exercises

1. **Basic pipeline:** Build a RAG system that lets you query a folder of `.txt` files. Print the retrieved chunks so you can see what the model is working with.

2. **Chunking experiment:** Take a single long document and chunk it three ways (fixed-size at 256, 512, and 1024 tokens). Query the same question against all three and compare answer quality.

3. **Add reranking:** Take the basic pipeline and add a cross-encoder reranker. Does retrieval quality improve? Compare the ranked order before and after reranking.

4. **Implement HyDE:** Add HyDE retrieval to your pipeline. For which types of queries does it help the most? (Hypothesis: short, vague queries benefit more than specific ones.)

5. **Build an evaluator:** Create a test set of 10-20 (question, expected answer) pairs about your document collection. Write a script that runs each question through your RAG system and computes faithfulness and relevance scores.

6. **Hybrid search:** Implement hybrid search using BM25 + vector search with RRF fusion. Compare retrieval recall against pure vector search on queries that contain specific product names or error codes.

---

## Key Takeaways

- **RAG is the #1 production pattern** because it solves LLM's biggest weakness: access to private, up-to-date, specific information.

- **The pipeline has two phases:** Indexing (offline, done once) and Retrieval (real-time, done per query). Mixing them up causes confusion.

- **Chunking strategy matters more than most people expect.** Start with recursive splitting; upgrade to semantic chunking when quality matters.

- **Always use the same embedding model for indexing and retrieval.** This is the most common source of silent failures.

- **Retrieve broadly, rerank precisely.** Fetch 15-20 candidates with vector search; use a cross-encoder to select the top 3-5.

- **Hybrid search beats pure vector search** for technical content with specific terminology, proper nouns, or exact-match requirements.

- **Parent-child chunking** is the practical solution to the small-chunk-for-embedding vs. large-chunk-for-context tension.

- **Always evaluate your retrieval.** Log queries, retrieved chunks, and answers. You can't improve what you can't measure.

- **The most common RAG failure is retrieval**, not generation. If the right chunks aren't being retrieved, no amount of prompt engineering will fix the answer.

---

*Next up: [Chapter 04 — Context Compression](../04-context-compression/README.md), where we tackle what to do when you have too much context.*
