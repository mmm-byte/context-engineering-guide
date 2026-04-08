# Chapter 04: Context Compression

> **What You'll Learn**
>
> - Why compressing context can improve answer quality, not just reduce cost
> - How to manage conversation history intelligently: sliding windows, summarization, and token-aware truncation
> - Document compression techniques: extractive, LLM-based, and map-reduce
> - How to build a token budget allocator that splits your context window across competing needs
> - How to rank and prioritize context when you can't fit everything
> - The compression-quality tradeoff and how to navigate it

---

There's an assumption developers often make when they first start working with LLMs: more context is better. If the context window is 128K tokens, why not use all of it?

The reality is more nuanced. Yes, more context can mean more information. But it also means higher latency, higher cost, and a real phenomenon called the "lost in the middle" problem — where LLMs pay disproportionate attention to the beginning and end of long contexts while missing important details buried in the middle.

Context compression is the practice of making your context window *denser with signal* — keeping what matters, removing what doesn't.

This chapter teaches you how to do that well.

---

## Why Compression Matters

### Cost and Latency

Token costs are real. A simple calculation:

```
GPT-4o:           $2.50 / 1M input tokens
GPT-4o-mini:      $0.15 / 1M input tokens

An app with 5,000 queries/day, avg 4,000 tokens of context each:
= 20M tokens/day
= GPT-4o:     $50/day = $18,000/year
= GPT-4o-mini: $3/day = $1,095/year

Cut context by 50%? Cut your bill in half.
```

Latency scales with input length too. Time-to-first-token roughly doubles as you go from 2K to 16K tokens. Users notice.

### The "Lost in the Middle" Problem

Research has shown that transformer-based LLMs perform best when key information is at the **beginning or end** of the context window. Information in the middle is disproportionately under-attended.

```
Performance on question answering with key info at different positions:

[Start] ████████████████████  ~90% accuracy
[ 25%] ████████████          ~75% accuracy
[ 50%] ████████              ~65% accuracy  ← the "valley"
[ 75%] ████████████          ~75% accuracy
[ End] ████████████████████  ~88% accuracy
```

Compression helps by removing filler — so the signal is more concentrated and more likely to land at a strong-attention position.

### The Compression-Quality Tradeoff

Compression is never free. There's always a tradeoff:

```
                    HIGH QUALITY
                         │
        ┌────────────────┼────────────────┐
        │                │                │
FULL    │         SWEET  │       OVER-    │
CONTEXT │         SPOT   │       COMPRESSED
        │                │                │
        └────────────────┼────────────────┘
                         │
                   LOW QUALITY
  ◄────────────────────────────────────────►
  MORE TOKENS                         FEWER TOKENS
  (expensive, slow, noisy)            (cheap, fast, lossy)
```

The goal is finding the sweet spot: compress enough to stay within budget, but not so much that you lose the information the model needs to answer well.

Different content has different compression tolerances:
- **Conversation history:** Can often be aggressively summarized. Users rarely need verbatim recall of what they said 20 turns ago.
- **Retrieved documents:** Need careful treatment. Specific facts, numbers, and names are easy to lose.
- **System prompts:** Generally can't be compressed — they define behavior.
- **Code:** Almost never compress. Syntax matters and paraphrasing breaks it.

---

## Conversation History Management

Conversations are the easiest place to start compressing. Here are three strategies, from simple to sophisticated.

### Strategy 1: Sliding Window

The simplest approach: keep only the last N messages.

```python
from openai import OpenAI

client = OpenAI()

class SlidingWindowHistory:
    """
    Maintains a fixed-size window of recent conversation turns.
    
    Pros: Simple, deterministic, zero extra API calls.
    Cons: Hard cutoff — context drops off a cliff at the window boundary.
          The LLM has no memory of anything before the window.
    """
    
    def __init__(self, max_turns: int = 10):
        """
        max_turns: number of user+assistant turn pairs to keep.
        Each turn is 2 messages (user + assistant).
        """
        self.max_turns = max_turns
        self.history: list[dict] = []
    
    def add_turn(self, user_message: str, assistant_message: str) -> None:
        """Add a completed turn to history."""
        self.history.append({"role": "user", "content": user_message})
        self.history.append({"role": "assistant", "content": assistant_message})
    
    def get_messages(self, system_prompt: str) -> list[dict]:
        """Get the windowed message list for the next API call."""
        # Keep only the last max_turns * 2 messages
        windowed = self.history[-(self.max_turns * 2):]
        return [{"role": "system", "content": system_prompt}] + windowed
    
    def chat(self, user_message: str, system_prompt: str) -> str:
        """Send a message and automatically manage history."""
        messages = self.get_messages(system_prompt)
        messages.append({"role": "user", "content": user_message})
        
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
        )
        
        answer = response.choices[0].message.content
        self.add_turn(user_message, answer)
        return answer


# Usage
chat = SlidingWindowHistory(max_turns=6)
system = "You are a helpful assistant."

answer1 = chat.chat("My name is Alex and I work at Acme Corp.", system)
answer2 = chat.chat("What products does my company make?", system)
# After 6 turns, the "My name is Alex" message will be forgotten
```

### Strategy 2: Summarization Chains

A smarter approach: when history gets too long, summarize the older messages into a compressed summary, then continue.

```python
import tiktoken

def count_tokens(text: str, model: str = "gpt-4o-mini") -> int:
    """Count tokens using tiktoken (same tokenizer OpenAI uses)."""
    try:
        enc = tiktoken.encoding_for_model(model)
    except KeyError:
        enc = tiktoken.get_encoding("cl100k_base")
    return len(enc.encode(text))


def count_message_tokens(messages: list[dict], model: str = "gpt-4o-mini") -> int:
    """Count total tokens across a list of messages."""
    total = 0
    for msg in messages:
        total += count_tokens(msg.get("content", ""))
        total += 4  # per-message overhead (role, separators)
    total += 2  # conversation priming overhead
    return total


class SummarizingHistory:
    """
    Conversation history that compresses old messages via summarization.
    
    When history exceeds the token budget, the oldest half is summarized
    into a compact paragraph. Recent messages stay verbatim.
    
    The LLM always sees:
    1. [Optional] A summary of older conversation
    2. The last N recent messages verbatim
    """
    
    def __init__(
        self,
        max_history_tokens: int = 2000,
        summary_model: str = "gpt-4o-mini",
        chat_model: str = "gpt-4o-mini",
    ):
        self.max_history_tokens = max_history_tokens
        self.summary_model = summary_model
        self.chat_model = chat_model
        self.history: list[dict] = []
        self.running_summary: str = ""
    
    def _summarize_messages(self, messages: list[dict]) -> str:
        """Summarize a block of conversation into a compact paragraph."""
        # Format messages for the summarizer
        conversation_text = "\n".join(
            f"{msg['role'].capitalize()}: {msg['content']}"
            for msg in messages
        )
        
        response = client.chat.completions.create(
            model=self.summary_model,
            messages=[
                {
                    "role": "system",
                    "content": """Summarize this conversation history concisely.
Focus on:
- Key facts the user shared (name, preferences, context)
- Important decisions or conclusions reached  
- Topics discussed and outcomes
- Any ongoing tasks or open questions

Write as a compact paragraph. Preserve specific details like names, numbers, and technical terms.""",
                },
                {"role": "user", "content": f"Conversation to summarize:\n{conversation_text}"},
            ],
            temperature=0.3,
            max_tokens=300,
        )
        
        return response.choices[0].message.content
    
    def _compress_if_needed(self) -> None:
        """
        If history is too long, summarize the first half.
        
        We keep the most recent messages verbatim (important for conversational
        coherence) and compress the older ones.
        """
        history_tokens = count_message_tokens(self.history)
        
        if history_tokens <= self.max_history_tokens:
            return  # Nothing to do
        
        # Find the midpoint — compress everything before it
        midpoint = len(self.history) // 2
        old_messages = self.history[:midpoint]
        self.history = self.history[midpoint:]
        
        # Summarize the old messages
        new_summary = self._summarize_messages(old_messages)
        
        # Merge with any existing running summary
        if self.running_summary:
            combined = f"{self.running_summary}\n\nMore recently: {new_summary}"
            # Summarize the combined summary if it's getting long
            if count_tokens(combined) > 500:
                response = client.chat.completions.create(
                    model=self.summary_model,
                    messages=[
                        {
                            "role": "system",
                            "content": "Merge these two conversation summaries into one concise paragraph.",
                        },
                        {"role": "user", "content": combined},
                    ],
                    temperature=0.3,
                    max_tokens=300,
                )
                self.running_summary = response.choices[0].message.content
            else:
                self.running_summary = combined
        else:
            self.running_summary = new_summary
        
        print(f"[History compressed: {history_tokens} → {count_message_tokens(self.history)} tokens]")
    
    def get_messages(self, system_prompt: str) -> list[dict]:
        """Build the full message list, including any summary."""
        messages = [{"role": "system", "content": system_prompt}]
        
        # Inject running summary as assistant context if it exists
        if self.running_summary:
            messages.append({
                "role": "system",
                "content": f"[Summary of earlier conversation: {self.running_summary}]",
            })
        
        messages.extend(self.history)
        return messages
    
    def chat(self, user_message: str, system_prompt: str) -> str:
        """Send a message with automatic history compression."""
        # Compress before adding new message
        self._compress_if_needed()
        
        messages = self.get_messages(system_prompt)
        messages.append({"role": "user", "content": user_message})
        
        response = client.chat.completions.create(
            model=self.chat_model,
            messages=messages,
        )
        
        answer = response.choices[0].message.content
        
        self.history.append({"role": "user", "content": user_message})
        self.history.append({"role": "assistant", "content": answer})
        
        return answer
```

### Strategy 3: Token-Aware Truncation

Sometimes you don't want summarization overhead — you just need to trim the history to fit within a precise token budget.

```python
def truncate_to_token_budget(
    messages: list[dict],
    budget: int,
    model: str = "gpt-4o-mini",
    preserve_system: bool = True,
    preserve_last_n_turns: int = 2,
) -> list[dict]:
    """
    Trim a message list to fit within a token budget.
    
    Removes messages from the MIDDLE of the conversation first,
    preserving the system prompt, the first context-setting message,
    and the most recent turns.
    
    This is better than truncating from the front because:
    - The system prompt must stay
    - Recent turns are essential for coherence
    - Early context (introductions, goals) often matters more than middle turns
    
    Args:
        messages: Full conversation history
        budget: Maximum token count to hit
        preserve_system: Never remove system messages
        preserve_last_n_turns: Minimum recent turns to keep (in pairs)
    
    Returns:
        Trimmed message list that fits within the budget
    """
    if count_message_tokens(messages, model) <= budget:
        return messages
    
    # Separate messages by type
    system_msgs = [m for m in messages if m["role"] == "system"] if preserve_system else []
    non_system = [m for m in messages if m["role"] != "system"]
    
    # Always keep the last N turns (2*N messages)
    keep_tail = non_system[-(preserve_last_n_turns * 2):]
    removable = non_system[:-(preserve_last_n_turns * 2)]
    
    # Calculate tokens consumed by what we must keep
    must_keep = system_msgs + keep_tail
    must_keep_tokens = count_message_tokens(must_keep, model)
    
    if must_keep_tokens > budget:
        # Even the minimum is over budget — trim from tail (last resort)
        result = system_msgs.copy()
        for msg in reversed(keep_tail):
            candidate = result + [msg]
            if count_message_tokens(candidate, model) <= budget:
                result.insert(len(system_msgs), msg)
        return result
    
    # Greedily add removable messages from front until budget is exhausted
    remaining_budget = budget - must_keep_tokens
    result_middle = []
    
    for msg in removable:
        msg_tokens = count_tokens(msg["content"], model) + 4
        if remaining_budget >= msg_tokens:
            result_middle.append(msg)
            remaining_budget -= msg_tokens
        else:
            # Budget exhausted — skip this message (it's in the middle anyway)
            pass
    
    return system_msgs + result_middle + keep_tail


# Usage
messages = [
    {"role": "system", "content": "You are a helpful coding assistant."},
    {"role": "user", "content": "Let's build a REST API"},
    {"role": "assistant", "content": "Sure! What language and framework?"},
    # ... many more messages ...
    {"role": "user", "content": "Now add authentication"},
    {"role": "assistant", "content": "Here's how to add JWT auth..."},
    {"role": "user", "content": "What about rate limiting?"},
]

trimmed = truncate_to_token_budget(messages, budget=1500)
print(f"Original: {count_message_tokens(messages)} tokens")
print(f"Trimmed:  {count_message_tokens(trimmed)} tokens")
```

---

## Document Compression Techniques

When retrieved documents are too long, you need to compress them before injecting them into context. Here are three approaches.

### Extractive Compression

Extract the most relevant sentences from a document without rewriting them. This is fast, lossless in the sense that no information is fabricated, and easy to implement.

```python
import numpy as np
from sentence_transformers import SentenceTransformer

class ExtractiveCompressor:
    """
    Selects the most relevant sentences from a document given a query.
    
    How it works:
    1. Split document into sentences
    2. Embed each sentence and the query
    3. Select sentences by similarity to the query
    4. Preserve original order (don't rerank by similarity)
    
    This is better than full document injection because:
    - Removes boilerplate and tangentially related paragraphs
    - Preserves exact wording (no hallucination risk)
    - Fast: just embedding + cosine similarity
    """
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
    
    def compress(
        self,
        document: str,
        query: str,
        max_sentences: int = 5,
        min_similarity: float = 0.4,
    ) -> str:
        """
        Extract the most query-relevant sentences from a document.
        
        Returns extracted sentences joined with spaces, preserving order.
        """
        # Split into sentences
        sentences = self._split_sentences(document)
        if not sentences:
            return document
        
        if len(sentences) <= max_sentences:
            return document  # Nothing to compress
        
        # Embed query and all sentences together (efficient)
        all_texts = [query] + sentences
        embeddings = self.model.encode(all_texts, show_progress_bar=False)
        
        query_embedding = embeddings[0]
        sentence_embeddings = embeddings[1:]
        
        # Compute similarity of each sentence to the query
        similarities = []
        for sent_emb in sentence_embeddings:
            sim = float(np.dot(query_embedding, sent_emb) / 
                       (np.linalg.norm(query_embedding) * np.linalg.norm(sent_emb)))
            similarities.append(sim)
        
        # Select top sentences by similarity, filter by minimum threshold
        ranked = sorted(
            enumerate(similarities),
            key=lambda x: x[1],
            reverse=True,
        )
        
        selected_indices = set()
        for idx, sim in ranked:
            if sim >= min_similarity and len(selected_indices) < max_sentences:
                selected_indices.add(idx)
        
        if not selected_indices:
            # Nothing passed threshold — return top 3 regardless
            selected_indices = {idx for idx, _ in ranked[:3]}
        
        # Reconstruct in original order
        extracted = [sentences[i] for i in sorted(selected_indices)]
        return " ".join(extracted)
    
    def _split_sentences(self, text: str) -> list[str]:
        """Split text into sentences."""
        import re
        # Basic sentence splitter — use spacy/nltk for production
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if len(s.strip()) > 20]


# Usage
compressor = ExtractiveCompressor()

document = """
Python is a high-level programming language known for its readability.
It was created by Guido van Rossum and first released in 1991.
Python supports multiple programming paradigms including procedural,
object-oriented, and functional programming.
The language has a large standard library that covers areas like
internet protocols, string processing, and web services.
Python is widely used in data science, machine learning, and web development.
Django and Flask are the two most popular Python web frameworks.
Django is a full-featured framework that follows the "batteries included" philosophy.
Flask is a microframework that is lightweight and highly extensible.
Both frameworks are used in production at large companies worldwide.
"""

query = "What web frameworks does Python have?"
compressed = compressor.compress(document, query, max_sentences=3)
print(f"Original: {len(document.split())} words")
print(f"Compressed: {len(compressed.split())} words")
print(f"\nExtracted:\n{compressed}")
```

### LLM-Based Compression

Use a small, fast LLM to rewrite a document into a compressed version that preserves information relevant to a specific query.

```python
def llm_compress_document(
    document: str,
    query: str,
    max_tokens: int = 200,
    model: str = "gpt-4o-mini",
) -> str:
    """
    Use an LLM to compress a document to only the query-relevant content.
    
    Unlike extractive compression, this can synthesize information
    across sentences. Useful when relevant information is scattered
    throughout a long document.
    
    Trade-off: Slightly higher latency, slight hallucination risk.
    Use extractive compression when exact wording matters (e.g., legal docs, code).
    Use LLM compression when synthesis and density matter.
    """
    # Quick check: if document already fits, don't bother
    if count_tokens(document) <= max_tokens:
        return document
    
    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": f"""Extract and compress the content most relevant to answering this question:
"{query}"

Rules:
- Include ONLY information relevant to the question
- Preserve exact numbers, names, and technical terms
- Be as concise as possible (target ~{max_tokens} tokens)
- If nothing in the document is relevant, respond with "NO_RELEVANT_CONTENT"
- Do not add information not in the original document""",
            },
            {"role": "user", "content": f"Document:\n{document}"},
        ],
        temperature=0.1,
        max_tokens=max_tokens + 50,  # slight buffer
    )
    
    result = response.choices[0].message.content.strip()
    
    if result == "NO_RELEVANT_CONTENT":
        return ""
    
    return result


def compress_chunks(
    chunks: list[dict],
    query: str,
    max_tokens_per_chunk: int = 200,
    model: str = "gpt-4o-mini",
) -> list[dict]:
    """
    Compress a list of retrieved RAG chunks for a specific query.
    
    This runs compressions in sequence. For production, consider
    running them concurrently with asyncio.gather().
    """
    compressed_chunks = []
    
    for chunk in chunks:
        original_tokens = count_tokens(chunk["document"])
        
        if original_tokens <= max_tokens_per_chunk:
            # Already small enough
            compressed_chunks.append(chunk)
            continue
        
        compressed_text = llm_compress_document(
            chunk["document"],
            query,
            max_tokens=max_tokens_per_chunk,
            model=model,
        )
        
        if compressed_text:  # Skip if nothing relevant
            compressed_chunk = dict(chunk)  # copy metadata
            compressed_chunk["document"] = compressed_text
            compressed_chunk["compressed"] = True
            compressed_chunk["original_tokens"] = original_tokens
            compressed_chunks.append(compressed_chunk)
    
    return compressed_chunks
```

### Map-Reduce for Long Documents

When a document is much longer than what fits in a single compression call, use map-reduce: compress each section independently, then combine.

```python
def map_reduce_compress(
    document: str,
    query: str,
    chunk_size: int = 2000,
    final_max_tokens: int = 500,
    model: str = "gpt-4o-mini",
) -> str:
    """
    Map-reduce compression for documents too long for a single LLM call.
    
    Map phase:   Compress each chunk independently against the query
    Reduce phase: Combine compressed chunks into a final summary
    
    This handles documents of arbitrary length.
    
    Example: A 50-page PDF → split into 25 chunks → compress each
             to 100 tokens → combine 25 summaries → final 500-token answer
    """
    # Split document into manageable chunks
    chunks = []
    words = document.split()
    chunk_words = chunk_size // 4  # rough token-to-word estimate
    
    for i in range(0, len(words), chunk_words):
        chunk = " ".join(words[i : i + chunk_words])
        if chunk.strip():
            chunks.append(chunk)
    
    if len(chunks) == 1:
        # Short enough for direct compression
        return llm_compress_document(document, query, max_tokens=final_max_tokens)
    
    print(f"Map-reduce: {len(chunks)} chunks → intermediate summaries → final synthesis")
    
    # MAP phase: compress each chunk
    intermediate_summaries = []
    for i, chunk in enumerate(chunks):
        summary = llm_compress_document(
            chunk, query, max_tokens=150, model=model
        )
        if summary:
            intermediate_summaries.append(summary)
            print(f"  Chunk {i+1}/{len(chunks)}: {len(chunk.split())} words → {len(summary.split())} words")
    
    if not intermediate_summaries:
        return "No relevant content found in the document."
    
    if len(intermediate_summaries) == 1:
        return intermediate_summaries[0]
    
    # REDUCE phase: synthesize intermediate summaries
    combined = "\n\n".join(
        f"[Section {i+1}] {s}" for i, s in enumerate(intermediate_summaries)
    )
    
    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": f"""Synthesize these section summaries into a single coherent answer to:
"{query}"

Rules:
- Combine related information from different sections
- Remove redundancy
- Preserve all specific facts, numbers, and names
- Target ~{final_max_tokens} tokens""",
            },
            {"role": "user", "content": combined},
        ],
        temperature=0.1,
        max_tokens=final_max_tokens + 50,
    )
    
    return response.choices[0].message.content
```

---

## Context Prioritization

When you have more context than fits in your budget, you need to decide what to keep. This is fundamentally a ranking problem.

```python
from dataclasses import dataclass
from enum import Enum


class ContextType(Enum):
    SYSTEM_PROMPT = "system_prompt"
    RETRIEVED_DOCUMENT = "retrieved_document"
    CONVERSATION_HISTORY = "conversation_history"
    USER_INSTRUCTION = "user_instruction"
    WORKING_MEMORY = "working_memory"


@dataclass
class ContextItem:
    content: str
    context_type: ContextType
    relevance_score: float = 1.0   # 0-1, how relevant to current query
    recency_score: float = 1.0     # 0-1, how recent (1=most recent)
    importance_score: float = 1.0  # 0-1, manually set importance
    
    @property
    def tokens(self) -> int:
        return count_tokens(self.content)
    
    @property
    def priority_score(self) -> float:
        """
        Combined priority score for ranking context items.
        
        Weights are tuned for typical chat + RAG applications.
        Adjust for your use case.
        """
        type_weights = {
            ContextType.SYSTEM_PROMPT:        1.0,   # Always highest priority
            ContextType.USER_INSTRUCTION:     0.95,
            ContextType.RETRIEVED_DOCUMENT:   0.8,
            ContextType.WORKING_MEMORY:       0.7,
            ContextType.CONVERSATION_HISTORY: 0.5,
        }
        
        type_weight = type_weights[self.context_type]
        
        return (
            type_weight * 0.4
            + self.relevance_score * 0.35
            + self.recency_score * 0.15
            + self.importance_score * 0.10
        )


def prioritize_context(
    items: list[ContextItem],
    token_budget: int,
    must_include: list[ContextItem] | None = None,
) -> list[ContextItem]:
    """
    Select context items that fit within a token budget, by priority.
    
    Algorithm:
    1. Always include must_include items first
    2. Rank remaining items by priority score
    3. Greedily add items until budget is exhausted
    
    Args:
        items: All available context items
        token_budget: Maximum total tokens
        must_include: Items that must be included regardless of score
                      (typically system prompt and current user message)
    
    Returns:
        Selected items sorted by priority (highest first)
    """
    must_include = must_include or []
    
    # Calculate tokens already committed
    committed_tokens = sum(item.tokens for item in must_include)
    remaining_budget = token_budget - committed_tokens
    
    if remaining_budget <= 0:
        return must_include
    
    # Sort candidates by priority, highest first
    candidates = sorted(
        [i for i in items if i not in must_include],
        key=lambda x: x.priority_score,
        reverse=True,
    )
    
    selected = list(must_include)
    
    for item in candidates:
        if item.tokens <= remaining_budget:
            selected.append(item)
            remaining_budget -= item.tokens
    
    return selected
```

---

## The Token Budget Allocator

In a real application, you're balancing multiple competing token consumers. Here's a systematic way to manage the entire context window.

```python
@dataclass
class TokenBudget:
    """
    Tracks token allocation across all parts of an LLM prompt.
    
    Typical allocation for a 16K context model:
    ┌─────────────────────────────────────────┐
    │ System prompt          1,500 tokens  9% │
    │ Retrieved context      6,000 tokens 38% │
    │ Conversation history   4,000 tokens 25% │
    │ Current message        1,000 tokens  6% │
    │ Response (output)      3,500 tokens 22% │
    └─────────────────────────────────────────┘
    """
    total_context_window: int
    output_reserve: int          # tokens reserved for the response
    system_prompt_budget: int
    retrieved_context_budget: int
    conversation_history_budget: int
    current_message_budget: int
    
    @property
    def input_budget(self) -> int:
        return self.total_context_window - self.output_reserve
    
    @property
    def allocated(self) -> int:
        return (
            self.system_prompt_budget
            + self.retrieved_context_budget
            + self.conversation_history_budget
            + self.current_message_budget
        )
    
    @property
    def slack(self) -> int:
        """Unallocated tokens available for overflow."""
        return self.input_budget - self.allocated
    
    def describe(self) -> str:
        bar_width = 40
        sections = [
            ("System",   self.system_prompt_budget,       "█"),
            ("Context",  self.retrieved_context_budget,   "▓"),
            ("History",  self.conversation_history_budget,"░"),
            ("Message",  self.current_message_budget,     "▒"),
            ("Output",   self.output_reserve,             "·"),
        ]
        lines = [f"Token Budget ({self.total_context_window:,} total)"]
        lines.append("─" * 50)
        for name, tokens, char in sections:
            pct = tokens / self.total_context_window
            bar = char * int(pct * bar_width)
            lines.append(f"  {name:<10} {bar:<40} {tokens:>6,} ({pct:.0%})")
        lines.append(f"  {'Slack':<10} {'':40} {self.slack:>6,}")
        return "\n".join(lines)


def make_budget(
    model: str = "gpt-4o-mini",
    retrieved_docs_count: int = 4,
    avg_doc_tokens: int = 400,
) -> TokenBudget:
    """
    Create a sensible default token budget for a RAG chat application.
    
    Adjust these based on your specific needs.
    """
    model_context_windows = {
        "gpt-4o-mini":    128_000,
        "gpt-4o":         128_000,
        "gpt-4-turbo":    128_000,
        "claude-3-haiku": 200_000,
        "claude-3-sonnet":200_000,
    }
    
    total = model_context_windows.get(model, 16_000)
    
    # Conservative allocation — leave room for prompts to grow
    output_reserve = min(4096, total // 8)
    input_budget = total - output_reserve
    
    return TokenBudget(
        total_context_window=total,
        output_reserve=output_reserve,
        system_prompt_budget=min(2000, input_budget // 10),
        retrieved_context_budget=retrieved_docs_count * avg_doc_tokens,
        conversation_history_budget=min(4000, input_budget // 4),
        current_message_budget=min(1000, input_budget // 16),
    )


class BudgetedContextAssembler:
    """
    Assembles the final prompt while respecting per-section token budgets.
    
    This is the top-level orchestrator that combines all the compression
    strategies we've built in this chapter.
    """
    
    def __init__(
        self,
        budget: TokenBudget,
        compressor: ExtractiveCompressor,
        history: SummarizingHistory,
    ):
        self.budget = budget
        self.compressor = compressor
        self.history = history
    
    def assemble(
        self,
        system_prompt: str,
        retrieved_chunks: list[dict],
        current_query: str,
        query_for_compression: str | None = None,
    ) -> list[dict]:
        """
        Build the final message list, respecting all token budgets.
        
        1. System prompt: truncated to budget if over
        2. Retrieved context: compressed per-chunk to fit budget
        3. Conversation history: trimmed to budget using sliding window
        4. Current message: truncated if over budget (rarely needed)
        
        Returns ready-to-send messages list.
        """
        compress_query = query_for_compression or current_query
        messages = []
        
        # 1. System prompt — truncate if over budget
        system_tokens = count_tokens(system_prompt)
        if system_tokens > self.budget.system_prompt_budget:
            # Hard truncate (in real apps, write tighter system prompts instead)
            enc = tiktoken.encoding_for_model("gpt-4o-mini")
            system_prompt = enc.decode(
                enc.encode(system_prompt)[:self.budget.system_prompt_budget]
            )
            print(f"[WARNING] System prompt truncated to {self.budget.system_prompt_budget} tokens")
        messages.append({"role": "system", "content": system_prompt})
        
        # 2. Retrieved context — compress each chunk to fit budget
        if retrieved_chunks:
            per_chunk_budget = self.budget.retrieved_context_budget // max(len(retrieved_chunks), 1)
            
            context_parts = []
            total_context_tokens = 0
            
            for i, chunk in enumerate(retrieved_chunks):
                chunk_tokens = count_tokens(chunk["document"])
                
                if chunk_tokens > per_chunk_budget:
                    # Compress this chunk
                    compressed = self.compressor.compress(
                        chunk["document"],
                        compress_query,
                        max_sentences=max(3, per_chunk_budget // 30),
                    )
                else:
                    compressed = chunk["document"]
                
                source = chunk.get("metadata", {}).get("filename", f"doc{i+1}")
                context_parts.append(f"[{i+1}] {source}:\n{compressed}")
                total_context_tokens += count_tokens(compressed)
                
                if total_context_tokens >= self.budget.retrieved_context_budget:
                    break  # Budget exhausted
            
            context_block = "\n\n".join(context_parts)
            messages.append({
                "role": "system",
                "content": f"Relevant documentation:\n{context_block}",
            })
        
        # 3. Conversation history — use summarizing history's window
        history_messages = self.history.get_messages("")  # get without system prompt
        history_only = [m for m in history_messages if m["role"] != "system"]
        trimmed_history = truncate_to_token_budget(
            history_only,
            budget=self.budget.conversation_history_budget,
        )
        messages.extend(trimmed_history)
        
        # 4. Current user message
        messages.append({"role": "user", "content": current_query})
        
        # Log budget usage
        total_tokens = count_message_tokens(messages)
        print(f"[Budget] {total_tokens:,}/{self.budget.input_budget:,} input tokens used "
              f"({total_tokens/self.budget.input_budget:.0%})")
        
        return messages
```

---

## Complete Working Example: Smart Conversation Manager

Here's a self-contained system that combines all the compression strategies into a production-ready conversation manager.

```python
"""
smart_conversation_manager.py — A production-ready conversation manager with
automatic compression, token budgeting, and history summarization.

Usage:
    manager = SmartConversationManager(system_prompt="You are a helpful assistant.")
    response = manager.chat("Tell me about Python")
    response = manager.chat("What about its web frameworks?")  # uses compressed history
    
    # Get stats on compression savings
    print(manager.stats())

Requirements:
    pip install openai tiktoken sentence-transformers
"""

from dataclasses import dataclass, field
import time


@dataclass
class ConversationStats:
    total_turns: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    compression_events: int = 0
    tokens_saved_by_compression: int = 0
    
    def describe(self) -> str:
        if self.total_turns == 0:
            return "No turns yet."
        avg_input = self.total_input_tokens / self.total_turns
        return (
            f"Conversation stats ({self.total_turns} turns):\n"
            f"  Avg input tokens/turn:  {avg_input:,.0f}\n"
            f"  Total input tokens:     {self.total_input_tokens:,}\n"
            f"  Total output tokens:    {self.total_output_tokens:,}\n"
            f"  Compression events:     {self.compression_events}\n"
            f"  Tokens saved:           {self.tokens_saved_by_compression:,}"
        )


class SmartConversationManager:
    """
    A conversation manager that automatically compresses history to stay
    within a token budget while preserving conversational coherence.
    
    Features:
    - Automatic summarization of old messages when history gets long
    - Extractive compression of injected documents
    - Token budget enforcement across all prompt sections
    - Stats tracking for cost monitoring
    """
    
    def __init__(
        self,
        system_prompt: str,
        model: str = "gpt-4o-mini",
        max_history_tokens: int = 3000,
        output_reserve: int = 1000,
    ):
        self.system_prompt = system_prompt
        self.model = model
        self.max_history_tokens = max_history_tokens
        self.output_reserve = output_reserve
        
        self.history: list[dict] = []
        self.summary: str = ""
        self.stats = ConversationStats()
        self.compressor = ExtractiveCompressor()
        self._client = OpenAI()
    
    def _compress_history(self) -> None:
        """Summarize the oldest half of history when it gets too long."""
        history_tokens = count_message_tokens(self.history)
        
        if history_tokens <= self.max_history_tokens:
            return
        
        midpoint = len(self.history) // 2
        old_messages = self.history[:midpoint]
        self.history = self.history[midpoint:]
        
        conversation_text = "\n".join(
            f"{m['role'].title()}: {m['content']}" for m in old_messages
        )
        
        response = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": "Summarize this conversation. Focus on key facts, decisions, and context. Be concise.",
                },
                {"role": "user", "content": conversation_text},
            ],
            temperature=0.2,
            max_tokens=300,
        )
        
        new_summary = response.choices[0].message.content
        
        if self.summary:
            self.summary = f"{self.summary} Later: {new_summary}"
        else:
            self.summary = new_summary
        
        tokens_before = history_tokens
        tokens_after = count_message_tokens(self.history)
        saved = tokens_before - tokens_after
        
        self.stats.compression_events += 1
        self.stats.tokens_saved_by_compression += saved
        
        print(f"[Auto-compressed history: -{saved} tokens]")
    
    def _build_messages(
        self,
        user_message: str,
        injected_docs: list[dict] | None = None,
    ) -> list[dict]:
        """Assemble the full message list with optional document injection."""
        messages = [{"role": "system", "content": self.system_prompt}]
        
        # Inject summary of compressed history
        if self.summary:
            messages.append({
                "role": "system",
                "content": f"[Earlier in this conversation: {self.summary}]",
            })
        
        # Inject compressed documents if provided
        if injected_docs:
            doc_parts = []
            for i, doc in enumerate(injected_docs):
                # Extractively compress each doc against the user's question
                compressed = self.compressor.compress(
                    doc["document"],
                    user_message,
                    max_sentences=4,
                )
                source = doc.get("metadata", {}).get("filename", f"doc{i+1}")
                doc_parts.append(f"[{i+1}] {source}:\n{compressed}")
            
            messages.append({
                "role": "system",
                "content": "Relevant context:\n" + "\n\n".join(doc_parts),
            })
        
        # Add conversation history
        messages.extend(self.history)
        
        # Add current message
        messages.append({"role": "user", "content": user_message})
        
        return messages
    
    def chat(
        self,
        user_message: str,
        injected_docs: list[dict] | None = None,
        temperature: float = 0.7,
    ) -> str:
        """
        Send a message and get a response, with automatic compression.
        
        Args:
            user_message: The user's input
            injected_docs: Optional list of RAG chunks to inject
            temperature: Generation temperature
        
        Returns:
            The assistant's response
        """
        start_time = time.time()
        
        # Compress history if needed
        self._compress_history()
        
        # Build message list
        messages = self._build_messages(user_message, injected_docs)
        
        # Track input tokens before the call
        input_tokens = count_message_tokens(messages)
        
        # Generate response
        response = self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=self.output_reserve,
        )
        
        answer = response.choices[0].message.content
        output_tokens = response.usage.completion_tokens
        
        # Update history and stats
        self.history.append({"role": "user", "content": user_message})
        self.history.append({"role": "assistant", "content": answer})
        
        self.stats.total_turns += 1
        self.stats.total_input_tokens += input_tokens
        self.stats.total_output_tokens += output_tokens
        
        elapsed = time.time() - start_time
        print(f"[Turn {self.stats.total_turns}: {input_tokens} input tokens, {elapsed:.1f}s]")
        
        return answer
    
    def print_stats(self) -> None:
        print(self.stats.describe())
    
    def reset(self) -> None:
        """Clear conversation history and summary."""
        self.history = []
        self.summary = ""
        print("Conversation reset.")


# Example usage
if __name__ == "__main__":
    manager = SmartConversationManager(
        system_prompt="""You are a knowledgeable Python tutor.
Help users learn Python concepts clearly and concisely.
Use examples when helpful.""",
        model="gpt-4o-mini",
        max_history_tokens=2000,
    )
    
    turns = [
        "My name is Sam and I'm learning Python for data science.",
        "Can you explain what list comprehensions are?",
        "How are they different from regular for loops?",
        "Can you show me an example with filtering?",
        "What about nested list comprehensions?",
        "Are there any cases where I should avoid them?",
        "Thanks! Can you remind me of your first recommendation from this conversation?",
    ]
    
    for turn in turns:
        print(f"\nUser: {turn}")
        response = manager.chat(turn)
        print(f"Assistant: {response[:200]}...")
    
    print("\n" + "="*50)
    manager.print_stats()
```

---

## Document Compressor Utility

A standalone utility for compressing documents before they hit the context window, useful in any RAG pipeline.

```python
"""
document_compressor.py — Compress retrieved documents to fit token budgets.

Supports three strategies:
- "extractive": Fast, no hallucination risk, preserves exact text
- "llm":        Slow, synthesizes across sentences, better for scattered info
- "auto":       Pick strategy based on document length and type

Usage:
    compressor = DocumentCompressor(strategy="auto")
    compressed = compressor.compress_batch(chunks, query, max_tokens_total=1200)
"""

from enum import Enum
from typing import Literal


class CompressionStrategy(Enum):
    EXTRACTIVE = "extractive"
    LLM = "llm"
    AUTO = "auto"


class DocumentCompressor:
    """
    Compresses retrieved documents to fit within a token budget.
    
    Choosing between extractive and LLM compression:
    
    Use EXTRACTIVE when:
    - Document contains code (compression might break syntax)
    - Exact wording matters (legal, medical, contractual)
    - Latency is critical (extractive is ~10x faster)
    - Document is already focused
    
    Use LLM compression when:
    - Relevant information is scattered across the document
    - Document has a lot of boilerplate to cut
    - You need synthesis across multiple paragraphs
    """
    
    def __init__(
        self,
        strategy: Literal["extractive", "llm", "auto"] = "auto",
        extractive_model: str = "all-MiniLM-L6-v2",
        llm_model: str = "gpt-4o-mini",
    ):
        self.strategy = CompressionStrategy(strategy)
        self.llm_model = llm_model
        self._extractive = ExtractiveCompressor(extractive_model)
        self._client = OpenAI()
    
    def _should_use_llm(self, document: str, max_tokens: int) -> bool:
        """Decide whether to use LLM compression vs extractive."""
        doc_tokens = count_tokens(document)
        compression_ratio = max_tokens / doc_tokens
        
        # Use LLM compression only when heavy compression is needed
        # and document doesn't contain code
        contains_code = any(
            indicator in document
            for indicator in ["def ", "class ", "import ", "```", "    if "]
        )
        
        return (
            not contains_code
            and compression_ratio < 0.4  # compressing by >60%
            and doc_tokens > 500          # worth the LLM overhead
        )
    
    def compress(
        self,
        document: str,
        query: str,
        max_tokens: int = 300,
    ) -> str:
        """Compress a single document."""
        doc_tokens = count_tokens(document)
        
        if doc_tokens <= max_tokens:
            return document  # No compression needed
        
        strategy = self.strategy
        if strategy == CompressionStrategy.AUTO:
            strategy = (
                CompressionStrategy.LLM
                if self._should_use_llm(document, max_tokens)
                else CompressionStrategy.EXTRACTIVE
            )
        
        if strategy == CompressionStrategy.EXTRACTIVE:
            max_sentences = max(2, max_tokens // 25)  # rough estimate
            return self._extractive.compress(document, query, max_sentences=max_sentences)
        
        else:  # LLM
            return llm_compress_document(
                document, query, max_tokens=max_tokens, model=self.llm_model
            )
    
    def compress_batch(
        self,
        chunks: list[dict],
        query: str,
        max_tokens_total: int = 1200,
    ) -> list[dict]:
        """
        Compress a list of chunks to fit within a total token budget.
        
        Distributes budget evenly across chunks, then compresses each.
        Chunks that produce no relevant content after compression are dropped.
        """
        if not chunks:
            return []
        
        per_chunk_budget = max_tokens_total // len(chunks)
        
        compressed = []
        for chunk in chunks:
            text = self.compress(chunk["document"], query, max_tokens=per_chunk_budget)
            if text.strip():
                result = dict(chunk)
                result["document"] = text
                result["original_tokens"] = count_tokens(chunk["document"])
                result["compressed_tokens"] = count_tokens(text)
                compressed.append(result)
        
        total_tokens = sum(count_tokens(c["document"]) for c in compressed)
        savings = sum(
            c.get("original_tokens", 0) - c.get("compressed_tokens", 0)
            for c in compressed
        )
        
        print(f"[Compression: {len(chunks)} → {len(compressed)} chunks, "
              f"{total_tokens} tokens total, saved ~{savings} tokens]")
        
        return compressed
```

---

## Exercises

1. **Measure compression impact:** Take a long article (>3,000 words). Create a set of 10 questions about it. Run each question through three versions of your RAG system: (a) full document, (b) extractive compression to 500 tokens, (c) LLM compression to 500 tokens. Compare answer quality.

2. **Build a sliding window chat:** Implement `SlidingWindowHistory` and have a 20-turn conversation. At turn 15, ask a question that references turn 2. Does the sliding window cause a failure? How would you fix it without full summarization?

3. **Token budget profiler:** Add token counting to an existing chat application. Log how many tokens each section uses per request: system prompt, retrieved context, history, user message. Which section grows the fastest? Which is most compressible?

4. **Map-reduce challenge:** Download a PDF (use `pypdf`) and run map-reduce compression to answer a specific question about it. How does quality compare to extractive compression of the same document?

5. **Compression quality benchmark:** Create a ground-truth dataset: 20 (document, query, answer) triples where the answer is a specific sentence in the document. Run extractive and LLM compression on each document, then check whether the answer sentence survived compression. Report recall rates.

6. **Build a compression-aware RAG:** Integrate the `DocumentCompressor` and `SmartConversationManager` from this chapter into the RAG system you built in Chapter 03. The combined system should: retrieve → rerank → compress → chat, all within a defined token budget.

---

## Key Takeaways

- **"More context is better" is a myth.** Long contexts increase cost, latency, and the risk of "lost in the middle" — where models ignore information buried in the middle of a long prompt.

- **Conversation history is the most compressible context.** Users rarely need verbatim recall of old turns. A well-written summary of the first 20 turns often works as well as the raw messages.

- **Extractive compression is your default.** It's fast, has zero hallucination risk, and often sufficient. Upgrade to LLM compression only when relevant information is scattered throughout a long document.

- **Map-reduce handles arbitrary document lengths.** When a document is too long for a single compression pass, split → compress each section → synthesize. This scales to any length.

- **Token budgets enforce discipline.** Building a `TokenBudget` object forces you to think explicitly about how you're using the context window, and makes it easy to rebalance when one section is growing too fast.

- **Always compress *after* retrieval, not before.** You need the full chunk during retrieval (for accurate similarity scoring). Compress to the query-relevant content only after you've decided which chunks to include.

- **The order you inject context matters.** Models attend most to the beginning and end. Put your most critical instructions and most relevant context first or last — never in the middle of a long context block.

- **Profile before you optimize.** Measure actual token usage per section in your application before writing compression logic. You might find that 80% of your tokens are going to a system prompt that could be tightened.

---

*Next up: [Chapter 05 — Tool Use and Agentic Patterns](../05-tool-use-agents/README.md), where context engineering meets multi-step execution.*
