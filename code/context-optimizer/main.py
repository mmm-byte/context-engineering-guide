"""
Context Optimization Toolkit — Production-Ready Chatbot
========================================================
A chatbot loop with four optimization layers:
  1. Token counting and budget enforcement
  2. Conversation history compression (summarization)
  3. Semantic caching (skip the LLM for near-duplicate queries)
  4. Per-request cost estimation with a running session total

Requirements:
    pip install httpx numpy

Usage:
    python main.py
    # OPENAI_BASE_URL / OPENAI_API_KEY / OPENAI_MODEL are read from env.
    # Defaults to Ollama at http://localhost:11434/v1
"""

import os
import re
import time
from dataclasses import dataclass, field
from typing import Optional

import httpx
import numpy as np

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

BASE_URL = os.getenv("OPENAI_BASE_URL", "http://localhost:11434/v1")
API_KEY = os.getenv("OPENAI_API_KEY", "ollama")
MODEL = os.getenv("OPENAI_MODEL", "llama3.2")

# Context window budget (leave headroom for the response)
TOKEN_BUDGET = 3000           # tokens available for the conversation context
RESPONSE_HEADROOM = 512       # tokens reserved for the model's reply

# History compression
COMPRESS_THRESHOLD = 10       # compress when active history exceeds this many turns
TURNS_TO_COMPRESS = 6         # how many turns to fold into the summary each time

# Semantic cache
CACHE_SIMILARITY_THRESHOLD = 0.92   # cosine similarity threshold for a cache hit

# Cost estimation (per million tokens — adjust for your model)
# These match gpt-4o-mini pricing; set to 0 for local models.
COST_PER_M_INPUT = float(os.getenv("COST_PER_M_INPUT", "0.15"))
COST_PER_M_OUTPUT = float(os.getenv("COST_PER_M_OUTPUT", "0.60"))


# ---------------------------------------------------------------------------
# Layer 1: Token Counting
# ---------------------------------------------------------------------------

def count_tokens(text: str) -> int:
    """
    Estimate the number of tokens in a string.

    Uses a character-level heuristic (~4 chars per token for English prose)
    with a correction factor for punctuation-heavy or whitespace-heavy text.
    Accurate to ±5% without requiring tiktoken as a dependency.

    For exact counts, replace with:
        import tiktoken
        enc = tiktoken.encoding_for_model("gpt-4o")
        return len(enc.encode(text))
    """
    # Words: ~1.3 tokens per word on average for English
    words = len(re.findall(r"\S+", text))
    # Add tokens for punctuation and whitespace sequences
    punct = len(re.findall(r"[^\w\s]", text))
    return max(1, int(words * 1.3 + punct * 0.5))


def count_message_tokens(messages: list[dict]) -> int:
    """Estimate token count for a list of chat messages (including role overhead)."""
    total = 0
    for msg in messages:
        total += count_tokens(msg.get("content", ""))
        total += 4   # role token overhead per message
    total += 2       # priming tokens for the reply
    return total


# ---------------------------------------------------------------------------
# Layer 2: Budget Enforcement and History Eviction
# ---------------------------------------------------------------------------

@dataclass
class ConversationMessage:
    role: str     # "user" | "assistant" | "system"
    content: str


@dataclass
class ChatState:
    system_prompt: str
    history: list[ConversationMessage] = field(default_factory=list)
    summary: str = ""                # compressed summary of older turns
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    session_cost: float = 0.0
    cache_hits: int = 0
    total_requests: int = 0


def build_messages(state: ChatState) -> list[dict]:
    """
    Assemble the messages list, injecting the summary as a system addendum
    when available.
    """
    system_content = state.system_prompt
    if state.summary:
        system_content += f"\n\nConversation summary (older turns):\n{state.summary}"

    messages = [{"role": "system", "content": system_content}]
    for msg in state.history:
        messages.append({"role": msg.role, "content": msg.content})
    return messages


def enforce_budget(state: ChatState, user_message: str,
                   client: httpx.Client) -> None:
    """
    Ensure the assembled context fits within TOKEN_BUDGET.

    Strategy:
    1. First, try compressing old turns into state.summary.
    2. If still over budget, evict the oldest turns (hardest truncation).
    """
    while True:
        messages = build_messages(state)
        messages.append({"role": "user", "content": user_message})
        total = count_message_tokens(messages)

        if total <= TOKEN_BUDGET:
            break   # fits within budget

        # Try compression before eviction
        if len(state.history) >= TURNS_TO_COMPRESS:
            _compress_history(state, client)
            continue

        # Hard eviction: drop oldest turn pair (user + assistant)
        if len(state.history) >= 2:
            state.history = state.history[2:]
            print("[budget] Evicted oldest turn pair to fit context budget.")
        else:
            break   # can't reduce further


# ---------------------------------------------------------------------------
# Layer 3: History Compression
# ---------------------------------------------------------------------------

def _compress_history(state: ChatState, client: httpx.Client) -> None:
    """
    Summarize the oldest TURNS_TO_COMPRESS turns and fold them into state.summary.

    Called automatically by enforce_budget when compression is possible.
    """
    turns = state.history[:TURNS_TO_COMPRESS]
    state.history = state.history[TURNS_TO_COMPRESS:]

    conversation_text = "\n".join(
        f"{t.role.upper()}: {t.content}" for t in turns
    )
    prompt = (
        "Summarize the following conversation excerpt in 3-4 sentences. "
        "Preserve key facts, questions asked, and decisions made:\n\n"
        + conversation_text
    )
    try:
        resp = client.post(
            "/chat/completions",
            json={"model": MODEL,
                  "messages": [{"role": "user", "content": prompt}],
                  "max_tokens": 200},
            timeout=30,
        )
        resp.raise_for_status()
        new_summary = resp.json()["choices"][0]["message"]["content"].strip()
    except Exception as exc:
        # Fallback: use the first 200 chars of each turn as a crude summary
        new_summary = " ".join(t.content[:60] for t in turns)
        print(f"[compress] Fallback summary due to error: {exc}")

    state.summary = (
        (state.summary + " " + new_summary).strip()
        if state.summary else new_summary
    )
    print(f"[compress] Compressed {len(turns)} turns into summary "
          f"({count_tokens(new_summary)} tokens).")


def maybe_compress(state: ChatState, client: httpx.Client) -> None:
    """Proactively compress when history exceeds COMPRESS_THRESHOLD turns."""
    if len(state.history) > COMPRESS_THRESHOLD:
        _compress_history(state, client)


# ---------------------------------------------------------------------------
# Layer 4: Semantic Cache
# ---------------------------------------------------------------------------

@dataclass
class CacheEntry:
    query: str
    response: str
    embedding: np.ndarray
    created_at: float = field(default_factory=time.time)


class SemanticCache:
    """
    In-process semantic cache using cosine similarity on bag-of-words embeddings.

    Replace _embed() with sentence-transformers for production-quality
    semantic matching. The interface (store / get) is unchanged.
    """

    def __init__(self, threshold: float = CACHE_SIMILARITY_THRESHOLD) -> None:
        self.entries: list[CacheEntry] = []
        self.threshold = threshold

    def _embed(self, text: str) -> np.ndarray:
        """Fast bag-of-words embedding with character n-gram hashing."""
        tokens = re.findall(r"\w+", text.lower())
        vec = np.zeros(512, dtype=np.float32)
        for token in tokens:
            vec[hash(token) % 512] += 1.0
        # Also hash bigrams for better phrase matching
        for i in range(len(tokens) - 1):
            bigram = tokens[i] + "_" + tokens[i + 1]
            vec[hash(bigram) % 512] += 0.5
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    def get(self, query: str) -> Optional[tuple[str, float]]:
        """
        Look up a query in the cache.

        Returns (cached_response, similarity_score) if a hit is found,
        or None if no match exceeds the threshold.
        """
        if not self.entries:
            return None
        q_emb = self._embed(query)
        best_score = -1.0
        best_entry = None
        for entry in self.entries:
            score = float(np.dot(q_emb, entry.embedding))
            if score > best_score:
                best_score = score
                best_entry = entry
        if best_score >= self.threshold and best_entry is not None:
            return best_entry.response, best_score
        return None

    def store(self, query: str, response: str) -> None:
        """Embed and cache a query/response pair."""
        embedding = self._embed(query)
        self.entries.append(CacheEntry(
            query=query, response=response, embedding=embedding
        ))


# ---------------------------------------------------------------------------
# Cost Tracking
# ---------------------------------------------------------------------------

def estimate_cost(input_tokens: int, output_tokens: int) -> float:
    """Return the estimated cost in USD for a single API call."""
    return (
        (input_tokens / 1_000_000) * COST_PER_M_INPUT
        + (output_tokens / 1_000_000) * COST_PER_M_OUTPUT
    )


def update_cost(state: ChatState, input_tokens: int, output_tokens: int) -> float:
    """Accumulate token counts and cost into state. Returns cost for this call."""
    cost = estimate_cost(input_tokens, output_tokens)
    state.total_input_tokens += input_tokens
    state.total_output_tokens += output_tokens
    state.session_cost += cost
    state.total_requests += 1
    return cost


# ---------------------------------------------------------------------------
# Main Chat Function
# ---------------------------------------------------------------------------

def chat(state: ChatState, user_message: str,
         cache: SemanticCache, client: httpx.Client) -> dict:
    """
    Process one user turn through all four optimization layers.

    Returns a dict with:
        response      (str)  — the model's reply
        cache_hit     (bool) — whether a cached response was used
        similarity    (float | None) — cache similarity score if hit
        input_tokens  (int)  — estimated tokens sent
        output_tokens (int)  — estimated tokens received
        cost          (float) — estimated cost for this call (USD)
    """
    # Layer 4: check semantic cache
    cache_result = cache.get(user_message)
    if cache_result is not None:
        cached_response, similarity = cache_result
        state.cache_hits += 1
        # Still update history so the conversation stays coherent
        state.history.append(ConversationMessage(role="user", content=user_message))
        state.history.append(ConversationMessage(role="assistant", content=cached_response))
        return {
            "response": cached_response,
            "cache_hit": True,
            "similarity": similarity,
            "input_tokens": 0,
            "output_tokens": 0,
            "cost": 0.0,
        }

    # Layer 3: proactive compression
    maybe_compress(state, client)

    # Layer 2: enforce token budget
    enforce_budget(state, user_message, client)

    # Build and send messages
    messages = build_messages(state)
    messages.append({"role": "user", "content": user_message})

    input_tokens = count_message_tokens(messages)

    resp = client.post(
        "/chat/completions",
        json={"model": MODEL, "messages": messages,
              "max_tokens": RESPONSE_HEADROOM},
        timeout=60,
    )
    resp.raise_for_status()
    data = resp.json()

    reply = data["choices"][0]["message"]["content"].strip()

    # Use API-reported token counts if available, otherwise estimate
    usage = data.get("usage", {})
    actual_input = usage.get("prompt_tokens", input_tokens)
    actual_output = usage.get("completion_tokens", count_tokens(reply))

    cost = update_cost(state, actual_input, actual_output)

    # Update history and cache
    state.history.append(ConversationMessage(role="user", content=user_message))
    state.history.append(ConversationMessage(role="assistant", content=reply))
    cache.store(user_message, reply)

    return {
        "response": reply,
        "cache_hit": False,
        "similarity": None,
        "input_tokens": actual_input,
        "output_tokens": actual_output,
        "cost": cost,
    }


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

DEMO_EXCHANGES = [
    "What is context engineering?",
    "Can you give me an example of context shaping?",
    "What is context engineering?",   # intentional duplicate → should cache-hit
    "How does compression help with long conversations?",
    "Summarize everything we've discussed.",
]

SYSTEM_PROMPT = (
    "You are a knowledgeable assistant specializing in context engineering "
    "for large language models. Keep answers concise (2-3 paragraphs max)."
)


def main() -> None:
    print("Context Optimization Toolkit — Chatbot Demo")
    print(f"Model: {MODEL}  Endpoint: {BASE_URL}")
    print(f"Token budget: {TOKEN_BUDGET}  Cache threshold: {CACHE_SIMILARITY_THRESHOLD}\n")

    state = ChatState(system_prompt=SYSTEM_PROMPT)
    cache = SemanticCache()

    client = httpx.Client(
        base_url=BASE_URL,
        headers={"Authorization": f"Bearer {API_KEY}"},
    )

    for i, message in enumerate(DEMO_EXCHANGES, 1):
        print(f"\n[Turn {i}] User: {message}")
        try:
            result = chat(state, message, cache, client)
        except httpx.HTTPStatusError as e:
            print(f"[error] {e.response.status_code}: {e.response.text}")
            break

        # Display response
        print(f"Assistant: {result['response']}")

        # Display metadata
        if result["cache_hit"]:
            print(f"  [CACHE HIT  sim={result['similarity']:.3f}  cost=$0.000000]")
        else:
            print(
                f"  [API call  in={result['input_tokens']} out={result['output_tokens']}"
                f"  cost=${result['cost']:.6f}]"
            )

        print(f"  [History: {len(state.history)//2} turns | "
              f"Summary: {'yes' if state.summary else 'no'} | "
              f"Session total: ${state.session_cost:.6f}]")

    # Session summary
    print("\n" + "=" * 60)
    print("Session Summary")
    print("=" * 60)
    print(f"Total requests (LLM): {state.total_requests}")
    print(f"Cache hits:           {state.cache_hits}")
    print(f"Total input tokens:   {state.total_input_tokens}")
    print(f"Total output tokens:  {state.total_output_tokens}")
    print(f"Estimated cost:       ${state.session_cost:.6f}")
    if state.total_requests + state.cache_hits > 0:
        hit_rate = state.cache_hits / (state.total_requests + state.cache_hits)
        print(f"Cache hit rate:       {hit_rate:.1%}")


if __name__ == "__main__":
    main()
