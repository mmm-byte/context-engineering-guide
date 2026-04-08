"""
Smart Document Q&A — RAG Pipeline
==================================
A complete retrieval-augmented generation pipeline that ingests documents,
stores them in ChromaDB, retrieves relevant passages, and generates grounded
answers with conversation memory.

Requirements:
    pip install chromadb sentence-transformers httpx

Usage:
    python main.py
    # or set environment variables for a different endpoint:
    # OPENAI_BASE_URL=https://api.openai.com/v1
    # OPENAI_API_KEY=sk-...
    # OPENAI_MODEL=gpt-4o-mini
"""

import os
import re
import textwrap
import uuid
from dataclasses import dataclass, field
from typing import Optional

import chromadb
import httpx
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

BASE_URL = os.getenv("OPENAI_BASE_URL", "http://localhost:11434/v1")
API_KEY = os.getenv("OPENAI_API_KEY", "ollama")
MODEL = os.getenv("OPENAI_MODEL", "llama3.2")

CHUNK_SIZE = 400          # target characters per chunk
CHUNK_OVERLAP = 80        # characters of overlap between adjacent chunks
TOP_K_RETRIEVE = 8        # candidates fetched from vector store
TOP_K_RERANK = 3          # passages kept after reranking
MAX_HISTORY_TURNS = 4     # conversation turns kept verbatim
EMBED_MODEL = "all-MiniLM-L6-v2"   # fast, 384-dim sentence-transformer


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------

@dataclass
class Chunk:
    """A piece of a document with its source metadata."""
    doc_id: str
    chunk_id: str
    text: str
    char_start: int


@dataclass
class ConversationTurn:
    role: str   # "user" or "assistant"
    content: str


@dataclass
class RAGPipeline:
    """Holds all pipeline state: the vector store, embedder, and conversation."""
    embedder: SentenceTransformer
    chroma_client: chromadb.Client
    collection: chromadb.Collection
    history: list[ConversationTurn] = field(default_factory=list)
    summary: str = ""   # rolling summary of older turns


# ---------------------------------------------------------------------------
# Step 1: Chunking
# ---------------------------------------------------------------------------

def chunk_document(doc_id: str, text: str,
                   size: int = CHUNK_SIZE,
                   overlap: int = CHUNK_OVERLAP) -> list[Chunk]:
    """
    Split a document into overlapping chunks at sentence boundaries.

    Prefers to break at sentence endings ('. ', '! ', '? ') so each chunk
    starts at a natural boundary. Falls back to hard character splits only
    when no sentence boundary is found within the window.
    """
    chunks: list[Chunk] = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + size, text_len)

        # Try to end at a sentence boundary within the window
        if end < text_len:
            # Look backwards from `end` for a sentence ending
            segment = text[start:end]
            last_break = max(
                segment.rfind(". "),
                segment.rfind("! "),
                segment.rfind("? "),
                segment.rfind("\n\n"),
            )
            if last_break > size // 2:
                end = start + last_break + 2   # include the terminating space

        chunk_text = text[start:end].strip()
        if chunk_text:
            chunks.append(Chunk(
                doc_id=doc_id,
                chunk_id=str(uuid.uuid4()),
                text=chunk_text,
                char_start=start,
            ))

        # Advance with overlap so adjacent chunks share context
        start = end - overlap if end < text_len else text_len

    return chunks


# ---------------------------------------------------------------------------
# Step 2: Embedding and Indexing
# ---------------------------------------------------------------------------

def index_documents(pipeline: RAGPipeline, documents: dict[str, str]) -> None:
    """
    Chunk all documents and upsert them into the ChromaDB collection.

    Args:
        pipeline: The initialized RAG pipeline.
        documents: Mapping of document_id → full_text.
    """
    all_chunks: list[Chunk] = []
    for doc_id, text in documents.items():
        all_chunks.extend(chunk_document(doc_id, text))

    print(f"[index] {len(documents)} documents → {len(all_chunks)} chunks")

    # Embed in a single batch for speed
    texts = [c.text for c in all_chunks]
    embeddings = pipeline.embedder.encode(texts, show_progress_bar=False).tolist()

    pipeline.collection.upsert(
        ids=[c.chunk_id for c in all_chunks],
        documents=texts,
        embeddings=embeddings,
        metadatas=[{"doc_id": c.doc_id, "char_start": c.char_start}
                   for c in all_chunks],
    )
    print(f"[index] Indexed {len(all_chunks)} chunks into ChromaDB")


# ---------------------------------------------------------------------------
# Step 3: Retrieval
# ---------------------------------------------------------------------------

def retrieve(pipeline: RAGPipeline, query: str, k: int = TOP_K_RETRIEVE) -> list[str]:
    """
    Embed the query and return the top-k matching chunk texts.
    """
    query_embedding = pipeline.embedder.encode([query], show_progress_bar=False).tolist()
    results = pipeline.collection.query(
        query_embeddings=query_embedding,
        n_results=k,
        include=["documents", "distances"],
    )
    return results["documents"][0]   # list[str]


# ---------------------------------------------------------------------------
# Step 4: Reranking (cross-encoder approximation)
# ---------------------------------------------------------------------------

def rerank(query: str, candidates: list[str], top_n: int = TOP_K_RERANK) -> list[str]:
    """
    Simple reranker using keyword overlap as a proxy for a cross-encoder.

    In production, replace this body with a cross-encoder model call:
        from sentence_transformers import CrossEncoder
        model = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
        scores = model.predict([(query, c) for c in candidates])

    The interface (query + candidates → reordered top-n) stays the same.
    """
    query_tokens = set(re.findall(r"\w+", query.lower()))

    def overlap_score(text: str) -> float:
        text_tokens = set(re.findall(r"\w+", text.lower()))
        if not text_tokens:
            return 0.0
        return len(query_tokens & text_tokens) / len(query_tokens | text_tokens)

    ranked = sorted(candidates, key=overlap_score, reverse=True)
    return ranked[:top_n]


# ---------------------------------------------------------------------------
# Step 5: Conversation Memory
# ---------------------------------------------------------------------------

def maybe_compress_history(pipeline: RAGPipeline,
                            llm_client: httpx.Client) -> None:
    """
    When history grows beyond MAX_HISTORY_TURNS, summarize the oldest half
    into pipeline.summary and remove those turns from the active list.
    """
    if len(pipeline.history) <= MAX_HISTORY_TURNS:
        return

    half = len(pipeline.history) // 2
    turns_to_summarize = pipeline.history[:half]
    pipeline.history = pipeline.history[half:]

    conversation_text = "\n".join(
        f"{t.role.upper()}: {t.content}" for t in turns_to_summarize
    )
    prompt = (
        "Summarize the following conversation excerpt in 2-3 sentences, "
        "preserving the key facts and questions discussed:\n\n"
        + conversation_text
    )
    response = llm_client.post(
        "/chat/completions",
        json={"model": MODEL,
              "messages": [{"role": "user", "content": prompt}],
              "max_tokens": 150},
    )
    new_summary = response.json()["choices"][0]["message"]["content"].strip()

    # Prepend to any existing summary
    pipeline.summary = (
        (pipeline.summary + " " + new_summary).strip()
        if pipeline.summary else new_summary
    )
    print(f"[memory] Compressed {half} turns into summary.")


# ---------------------------------------------------------------------------
# Step 6: Context Assembly and Generation
# ---------------------------------------------------------------------------

def build_system_prompt(retrieved_passages: list[str], summary: str) -> str:
    """
    Assemble the system prompt from retrieved passages and conversation summary.
    """
    passages_block = "\n\n---\n\n".join(
        f"[Passage {i+1}]\n{p}" for i, p in enumerate(retrieved_passages)
    )
    summary_block = (
        f"\n\nConversation so far (summary):\n{summary}" if summary else ""
    )
    return (
        "You are a document Q&A assistant. Answer the user's question using "
        "only the passages provided below. If the answer is not in the passages, "
        "say so. Cite passages by number, e.g. [Passage 2]."
        f"{summary_block}\n\n"
        "=== Retrieved Passages ===\n\n"
        + passages_block
    )


def answer(pipeline: RAGPipeline, llm_client: httpx.Client, question: str) -> str:
    """
    Full RAG turn: retrieve → rerank → assemble context → generate → update memory.
    """
    # Optionally compress old history before this turn
    maybe_compress_history(pipeline, llm_client)

    # Retrieve and rerank
    candidates = retrieve(pipeline, question)
    top_passages = rerank(question, candidates)

    # Build messages list
    system_prompt = build_system_prompt(top_passages, pipeline.summary)
    messages = [{"role": "system", "content": system_prompt}]

    # Append active history
    for turn in pipeline.history:
        messages.append({"role": turn.role, "content": turn.content})

    # Append current question
    messages.append({"role": "user", "content": question})

    # Call LLM
    resp = llm_client.post(
        "/chat/completions",
        json={"model": MODEL, "messages": messages, "max_tokens": 512},
        timeout=60,
    )
    resp.raise_for_status()
    reply = resp.json()["choices"][0]["message"]["content"].strip()

    # Update conversation history
    pipeline.history.append(ConversationTurn(role="user", content=question))
    pipeline.history.append(ConversationTurn(role="assistant", content=reply))

    return reply


# ---------------------------------------------------------------------------
# Setup helpers
# ---------------------------------------------------------------------------

def build_pipeline() -> RAGPipeline:
    """Initialize embedder, ChromaDB (in-memory), and collection."""
    print(f"[init] Loading embedder: {EMBED_MODEL}")
    embedder = SentenceTransformer(EMBED_MODEL)

    chroma_client = chromadb.Client()   # ephemeral in-process store
    # For persistence: chromadb.PersistentClient(path="./chroma_db")

    collection = chroma_client.get_or_create_collection(
        name="documents",
        metadata={"hnsw:space": "cosine"},
    )
    return RAGPipeline(
        embedder=embedder,
        chroma_client=chroma_client,
        collection=collection,
    )


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

SAMPLE_DOCUMENTS = {
    "context_engineering_intro": textwrap.dedent("""\
        Context engineering is the practice of deliberately shaping the information
        that a language model receives in its context window. Unlike prompt engineering,
        which focuses on wording a single instruction effectively, context engineering
        is a systems discipline: it covers how information is retrieved, compressed,
        structured, and prioritized across the entire conversation.

        The context window is finite. Every token spent on irrelevant information is a
        token taken away from something the model actually needs. Context engineers
        design pipelines that maximize signal density — the ratio of useful information
        to total tokens consumed.
    """),
    "rag_overview": textwrap.dedent("""\
        Retrieval-Augmented Generation (RAG) combines a retrieval system with a
        generative model. When a user asks a question, the pipeline first queries a
        vector store to find relevant passages from a document corpus, then injects
        those passages into the model's context before generation.

        The key insight behind RAG is that it is cheaper to store knowledge in a
        database than in model weights. Retrieval decouples knowledge from the model,
        allowing you to update the knowledge base without retraining.

        Chunking strategy significantly affects retrieval quality. Chunks that are too
        large include irrelevant sentences; chunks that are too small lose the
        surrounding context needed to interpret a passage correctly.
    """),
    "vector_databases": textwrap.dedent("""\
        Vector databases store numerical embeddings and support approximate nearest
        neighbor (ANN) search. Common options include ChromaDB, Qdrant, Weaviate,
        and Pinecone.

        ChromaDB is popular for local development because it runs entirely in-process
        with no external services required. For production, Qdrant offers good
        performance with a self-hosted Docker image.

        Embedding quality matters more than the choice of database. Two embeddings
        produced by different models cannot be meaningfully compared, so the model
        used at index time must be the same model used at query time.
    """),
}

DEMO_QUESTIONS = [
    "What is context engineering and how does it differ from prompt engineering?",
    "Why is chunking strategy important in RAG systems?",
    "Which vector database is best for local development?",
    "Can you recap what we've discussed so far?",  # tests conversation memory
]


def main() -> None:
    print("=" * 60)
    print("Smart Document Q&A — RAG Pipeline Demo")
    print("=" * 60)

    pipeline = build_pipeline()
    index_documents(pipeline, SAMPLE_DOCUMENTS)

    llm_client = httpx.Client(
        base_url=BASE_URL,
        headers={"Authorization": f"Bearer {API_KEY}"},
    )

    print("\nStarting Q&A session. Type 'quit' to exit.\n")

    for question in DEMO_QUESTIONS:
        print(f"\nQ: {question}")
        try:
            reply = answer(pipeline, llm_client, question)
            print(f"A: {reply}\n")
            print("-" * 60)
        except httpx.HTTPStatusError as e:
            print(f"[error] LLM request failed: {e.response.status_code} {e.response.text}")
            break
        except Exception as e:
            print(f"[error] {e}")
            break


if __name__ == "__main__":
    main()
