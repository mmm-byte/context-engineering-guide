# Chapter 08: Production Patterns

> **What You'll Learn**
>
> - Why AI demos routinely fail when deployed to real users — and what to do about it
> - How to implement semantic and embedding caching to slash latency and costs
> - Token budget management strategies that prevent runaway API bills
> - Model routing: automatically directing requests to the right model for the job
> - How to build evaluation harnesses that catch regressions before users do
> - What to log, trace, and monitor in production LLM applications
> - Reliability patterns: fallbacks, circuit breakers, and graceful degradation
> - Working implementations of each pattern, ready to adapt for your stack

---

## The Demo-to-Production Gap

Here's the uncomfortable truth: most AI demos work great. A polished notebook, a Streamlit app, a 3-minute screencast — the happy path looks magical. Then you deploy it, and within a week you're drowning in bug reports, API bills, and latency complaints.

The demo-to-production gap for AI applications is wider than for traditional software. Here's why:

**Input variability is brutal.** Your demo used 10 carefully crafted examples. Your users will send you 10,000 inputs you never anticipated. Typos, code-switching between languages, 50,000-character pastes, and questions entirely outside your intended scope.

**Context quality degrades at scale.** The retrieval system that returned perfect chunks during testing returns mediocre chunks when the database has 10 million documents instead of 1,000. Embedding drift, index staleness, and coverage gaps all emerge with scale.

**Costs compound fast.** A demo that calls GPT-4 on every keystroke works fine at 10 users. At 10,000 users, you've accidentally built a very expensive subscription business.

**Failures are invisible.** Traditional software fails loudly — exceptions, stack traces, 500 errors. LLM failures are silent: the model confidently returns a plausible-sounding wrong answer. You need evaluation infrastructure to catch these.

This chapter covers the patterns that bridge this gap. We'll build working implementations of each one.

---

## Context Caching Strategies

Caching is one of the highest-leverage production optimizations. A cache hit means zero latency, zero cost, and perfectly consistent responses.

### 1. Prompt Caching (Provider-Level)

Anthropic and OpenAI both offer server-side prompt caching. When you send the same prefix repeatedly (system prompt, static document, few-shot examples), the provider caches the processed KV state and charges you significantly less on subsequent calls.

```python
# prompt_cache.py
"""
Using Anthropic's prompt caching for static context.
Cache breakpoints tell Claude which parts of the prompt to cache.
"""

import anthropic

client = anthropic.Anthropic()

# Imagine this is a large legal document or knowledge base
LARGE_STATIC_DOCUMENT = """
[COMPANY POLICY DOCUMENT — 50,000 tokens]
Section 1: Employment Policies
...
Section 47: Data Retention
...
""" * 100  # Simulate a large document


def query_with_prompt_cache(user_question: str) -> dict:
    """
    Query with a large cached system context.
    The document content is cached after the first call.
    Subsequent calls are ~80% cheaper and much faster.
    """
    response = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=1024,
        system=[
            {
                "type": "text",
                "text": "You are a helpful assistant that answers questions about company policy.",
            },
            {
                "type": "text",
                "text": LARGE_STATIC_DOCUMENT,
                # This cache_control tells Anthropic to cache up to this point
                "cache_control": {"type": "ephemeral"}
            }
        ],
        messages=[{"role": "user", "content": user_question}]
    )

    # Check cache performance in usage stats
    usage = response.usage
    cache_stats = {
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "cache_creation_tokens": getattr(usage, "cache_creation_input_tokens", 0),
        "cache_read_tokens": getattr(usage, "cache_read_input_tokens", 0),
    }

    # On first call: cache_creation_tokens > 0, cache_read_tokens == 0
    # On subsequent calls: cache_creation_tokens == 0, cache_read_tokens > 0
    was_cache_hit = cache_stats["cache_read_tokens"] > 0
    savings_pct = (cache_stats["cache_read_tokens"] / max(cache_stats["input_tokens"], 1)) * 100

    return {
        "answer": response.content[0].text,
        "cache_hit": was_cache_hit,
        "estimated_savings_pct": round(savings_pct, 1),
        "usage": cache_stats
    }


# Usage demonstration
if __name__ == "__main__":
    questions = [
        "What is the company's vacation policy?",
        "How long are data retained under the retention policy?",
        "Can employees work remotely?",
    ]

    for i, question in enumerate(questions):
        result = query_with_prompt_cache(question)
        print(f"\nQ{i+1}: {question}")
        print(f"Cache hit: {result['cache_hit']}")
        print(f"Answer: {result['answer'][:100]}...")
        if result['cache_hit']:
            print(f"Estimated token savings: {result['estimated_savings_pct']}%")
```

**When to use prompt caching**: Any time your system prompt or context prefix is large (>1024 tokens for Anthropic) and reused across multiple requests. Knowledge base contents, long system instructions, and few-shot example sets are ideal candidates.

### 2. Semantic Caching

Prompt caching handles *identical* inputs. Semantic caching handles *similar* inputs — "what's the weather like?" and "how's the weather today?" should hit the same cache entry.

```python
# semantic_cache.py
"""
Semantic cache for LLM responses.
Caches based on embedding similarity rather than exact string match.
"""

import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class CacheEntry:
    query: str
    embedding: list[float]
    response: str
    model: str
    timestamp: float
    hit_count: int = 0
    ttl_seconds: float = 3600  # 1 hour default

    def is_expired(self) -> bool:
        return (time.time() - self.timestamp) > self.ttl_seconds


class SemanticCache:
    """
    In-memory semantic cache with cosine similarity lookup.

    For production, swap the in-memory store for:
    - Redis with vector search (Redis Stack)
    - Pinecone / Weaviate / Qdrant
    - pgvector (PostgreSQL extension)
    """

    def __init__(self, similarity_threshold: float = 0.92, max_size: int = 1000):
        self.threshold = similarity_threshold
        self.max_size = max_size
        self.entries: list[CacheEntry] = []
        self._stats = {"hits": 0, "misses": 0, "evictions": 0}

    def _cosine_similarity(self, a: list[float], b: list[float]) -> float:
        """Compute cosine similarity between two embedding vectors."""
        a_arr = np.array(a, dtype=np.float32)
        b_arr = np.array(b, dtype=np.float32)
        dot = np.dot(a_arr, b_arr)
        norm = np.linalg.norm(a_arr) * np.linalg.norm(b_arr)
        return float(dot / norm) if norm > 0 else 0.0

    def lookup(self, embedding: list[float]) -> Optional[CacheEntry]:
        """
        Find the most similar cached entry above the similarity threshold.
        Returns None if no match found.
        """
        best_score = 0.0
        best_entry: Optional[CacheEntry] = None

        # Evict expired entries first
        self.entries = [e for e in self.entries if not e.is_expired()]

        for entry in self.entries:
            score = self._cosine_similarity(embedding, entry.embedding)
            if score > best_score:
                best_score = score
                best_entry = entry

        if best_score >= self.threshold and best_entry is not None:
            best_entry.hit_count += 1
            self._stats["hits"] += 1
            return best_entry

        self._stats["misses"] += 1
        return None

    def store(
        self,
        query: str,
        embedding: list[float],
        response: str,
        model: str,
        ttl_seconds: float = 3600
    ) -> CacheEntry:
        """Store a new entry. Evicts LRU entry if at capacity."""
        if len(self.entries) >= self.max_size:
            # Evict the entry with the oldest timestamp and lowest hit count
            self.entries.sort(key=lambda e: (e.hit_count, e.timestamp))
            self.entries.pop(0)
            self._stats["evictions"] += 1

        entry = CacheEntry(
            query=query,
            embedding=embedding,
            response=response,
            model=model,
            timestamp=time.time(),
            ttl_seconds=ttl_seconds
        )
        self.entries.append(entry)
        return entry

    def stats(self) -> dict:
        """Return cache performance statistics."""
        total = self._stats["hits"] + self._stats["misses"]
        hit_rate = self._stats["hits"] / total if total > 0 else 0
        return {
            **self._stats,
            "total_requests": total,
            "hit_rate": round(hit_rate, 3),
            "cache_size": len(self.entries),
        }

    def invalidate(self, predicate=None):
        """
        Invalidate cache entries matching a predicate.
        If no predicate, invalidate everything.
        """
        if predicate is None:
            count = len(self.entries)
            self.entries = []
            return count
        before = len(self.entries)
        self.entries = [e for e in self.entries if not predicate(e)]
        return before - len(self.entries)


class CachedLLMClient:
    """
    LLM client wrapper with semantic caching built in.
    Drop-in replacement for direct API calls.
    """

    def __init__(
        self,
        cache: SemanticCache,
        embedding_model: str = "text-embedding-3-small",
        llm_model: str = "claude-sonnet-4-5"
    ):
        self.cache = cache
        self.embedding_model = embedding_model
        self.llm_model = llm_model
        self._openai = None
        self._anthropic = None

    def _get_embedding(self, text: str) -> list[float]:
        """Get embedding vector for a text string."""
        if self._openai is None:
            from openai import OpenAI
            self._openai = OpenAI()

        response = self._openai.embeddings.create(
            model=self.embedding_model,
            input=text
        )
        return response.data[0].embedding

    def _call_llm(self, prompt: str, system: str = "") -> str:
        """Make an uncached LLM call."""
        if self._anthropic is None:
            from anthropic import Anthropic
            self._anthropic = Anthropic()

        messages = [{"role": "user", "content": prompt}]
        response = self._anthropic.messages.create(
            model=self.llm_model,
            max_tokens=1024,
            system=system or "You are a helpful assistant.",
            messages=messages
        )
        return response.content[0].text

    def complete(
        self,
        prompt: str,
        system: str = "",
        ttl_seconds: float = 3600,
        bypass_cache: bool = False
    ) -> dict:
        """
        Complete a prompt with semantic caching.
        Returns response text plus cache metadata.
        """
        if not bypass_cache:
            embedding = self._get_embedding(prompt)
            cached = self.cache.lookup(embedding)
            if cached:
                return {
                    "response": cached.response,
                    "source": "cache",
                    "cached_query": cached.query,
                    "cache_hit_count": cached.hit_count,
                }

        # Cache miss — call the LLM
        response_text = self._call_llm(prompt, system)

        if not bypass_cache:
            embedding = self._get_embedding(prompt)  # Re-use if already computed
            self.cache.store(
                query=prompt,
                embedding=embedding,
                response=response_text,
                model=self.llm_model,
                ttl_seconds=ttl_seconds
            )

        return {
            "response": response_text,
            "source": "llm",
            "cache_hit_count": 0,
        }
```

### 3. Embedding Caching

Embeddings themselves are expensive to compute repeatedly. Cache them aggressively — the same document chunk embedded today produces the identical vector tomorrow (for the same model).

```python
# embedding_cache.py
"""
Persistent embedding cache using SQLite.
Avoids re-embedding the same text chunks on every restart.
"""

import hashlib
import json
import sqlite3
import time
from pathlib import Path
from typing import Optional


class EmbeddingCache:
    """
    SQLite-backed cache for embedding vectors.
    Keyed by (text_hash, model_name) — same text, different model = different cache entry.
    """

    def __init__(self, db_path: str = "embedding_cache.db"):
        self.db_path = Path(db_path)
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS embeddings (
                    text_hash TEXT NOT NULL,
                    model TEXT NOT NULL,
                    embedding_json TEXT NOT NULL,
                    text_preview TEXT,
                    created_at REAL DEFAULT (unixepoch()),
                    access_count INTEGER DEFAULT 0,
                    PRIMARY KEY (text_hash, model)
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_created ON embeddings(created_at)")

    def _hash_text(self, text: str) -> str:
        return hashlib.sha256(text.encode()).hexdigest()

    def get(self, text: str, model: str) -> Optional[list[float]]:
        """Retrieve a cached embedding, or None if not cached."""
        text_hash = self._hash_text(text)
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT embedding_json FROM embeddings WHERE text_hash = ? AND model = ?",
                (text_hash, model)
            ).fetchone()

            if row:
                # Update access count asynchronously in production
                conn.execute(
                    "UPDATE embeddings SET access_count = access_count + 1 WHERE text_hash = ? AND model = ?",
                    (text_hash, model)
                )
                return json.loads(row[0])

        return None

    def set(self, text: str, model: str, embedding: list[float]):
        """Store an embedding in the cache."""
        text_hash = self._hash_text(text)
        preview = text[:100].replace("\n", " ")

        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """INSERT OR REPLACE INTO embeddings
                   (text_hash, model, embedding_json, text_preview)
                   VALUES (?, ?, ?, ?)""",
                (text_hash, model, json.dumps(embedding), preview)
            )

    def get_or_embed(self, text: str, model: str, embed_fn) -> tuple[list[float], bool]:
        """
        Return (embedding, was_cached).
        Calls embed_fn(text) only on cache miss.
        """
        cached = self.get(text, model)
        if cached is not None:
            return cached, True

        embedding = embed_fn(text)
        self.set(text, model, embedding)
        return embedding, False

    def stats(self) -> dict:
        """Cache size and hit rate statistics."""
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT COUNT(*), SUM(access_count) FROM embeddings"
            ).fetchone()
            return {
                "cached_embeddings": row[0] or 0,
                "total_accesses": row[1] or 0,
            }

    def evict_old(self, days: int = 30) -> int:
        """Remove cache entries older than N days. Returns eviction count."""
        cutoff = time.time() - (days * 86400)
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                "DELETE FROM embeddings WHERE created_at < ?", (cutoff,)
            )
            return cursor.rowcount
```

---

## Cost Optimization

### Token Budget Manager

Without a budget manager, a single long document or a runaway agentic loop can consume your monthly allowance. This class enforces hard limits.

```python
# token_budget.py
"""
Token budget management for production LLM applications.
Tracks spending across requests and enforces per-user and global limits.
"""

import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional


# Approximate cost in USD per 1M tokens (update as pricing changes)
MODEL_COSTS = {
    "claude-opus-4-5":          {"input": 15.00,  "output": 75.00},
    "claude-sonnet-4-5":        {"input": 3.00,   "output": 15.00},
    "claude-haiku-4-5":         {"input": 0.80,   "output": 4.00},
    "gpt-4o":                   {"input": 5.00,   "output": 15.00},
    "gpt-4o-mini":              {"input": 0.15,   "output": 0.60},
    "text-embedding-3-small":   {"input": 0.02,   "output": 0.0},
}


@dataclass
class UsageRecord:
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    timestamp: float = field(default_factory=time.time)
    request_id: Optional[str] = None
    user_id: Optional[str] = None


class TokenBudgetManager:
    """
    Tracks token usage and enforces budget limits.

    Usage:
        manager = TokenBudgetManager(
            global_daily_budget_usd=100.0,
            per_user_daily_budget_usd=5.0
        )

        # Before making a call
        manager.check_budget(user_id="u123", estimated_tokens=2000, model="claude-opus-4-5")

        # After getting a response
        manager.record_usage(user_id="u123", model="claude-opus-4-5",
                             input_tokens=1800, output_tokens=400)
    """

    def __init__(
        self,
        global_daily_budget_usd: float = 1000.0,
        per_user_daily_budget_usd: float = 10.0,
        window_hours: float = 24.0
    ):
        self.global_budget = global_daily_budget_usd
        self.user_budget = per_user_daily_budget_usd
        self.window_seconds = window_hours * 3600
        self._records: list[UsageRecord] = []
        self._lock = threading.Lock()

    def _get_cost(self, model: str, input_tokens: int, output_tokens: int) -> float:
        """Calculate cost in USD for a given model and token counts."""
        costs = MODEL_COSTS.get(model, {"input": 5.0, "output": 15.0})
        return (input_tokens * costs["input"] + output_tokens * costs["output"]) / 1_000_000

    def _recent_records(self, since: float = None) -> list[UsageRecord]:
        """Get records within the time window."""
        cutoff = since or (time.time() - self.window_seconds)
        return [r for r in self._records if r.timestamp >= cutoff]

    def get_global_spend(self) -> float:
        """Total spend across all users in the current window."""
        return sum(r.cost_usd for r in self._recent_records())

    def get_user_spend(self, user_id: str) -> float:
        """Spend for a specific user in the current window."""
        return sum(
            r.cost_usd for r in self._recent_records()
            if r.user_id == user_id
        )

    def check_budget(
        self,
        model: str,
        estimated_input_tokens: int,
        estimated_output_tokens: int = 500,
        user_id: Optional[str] = None
    ) -> dict:
        """
        Check if a request fits within budget limits.
        Returns {"allowed": bool, "reason": str, "estimated_cost": float}
        """
        estimated_cost = self._get_cost(model, estimated_input_tokens, estimated_output_tokens)

        with self._lock:
            global_spend = self.get_global_spend()
            if global_spend + estimated_cost > self.global_budget:
                return {
                    "allowed": False,
                    "reason": f"Global daily budget exhausted (${global_spend:.2f} / ${self.global_budget:.2f})",
                    "estimated_cost": estimated_cost
                }

            if user_id:
                user_spend = self.get_user_spend(user_id)
                if user_spend + estimated_cost > self.user_budget:
                    return {
                        "allowed": False,
                        "reason": f"User daily budget exhausted (${user_spend:.4f} / ${self.user_budget:.2f})",
                        "estimated_cost": estimated_cost
                    }

        return {"allowed": True, "reason": "within budget", "estimated_cost": estimated_cost}

    def record_usage(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int,
        user_id: Optional[str] = None,
        request_id: Optional[str] = None
    ) -> UsageRecord:
        """Record actual token usage after a completed request."""
        cost = self._get_cost(model, input_tokens, output_tokens)
        record = UsageRecord(
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost,
            user_id=user_id,
            request_id=request_id
        )
        with self._lock:
            self._records.append(record)
            # Trim old records to avoid unbounded growth
            cutoff = time.time() - self.window_seconds * 2
            self._records = [r for r in self._records if r.timestamp >= cutoff]

        return record

    def summary(self) -> dict:
        """Budget utilization summary."""
        recent = self._recent_records()
        global_spend = sum(r.cost_usd for r in recent)

        # Per-model breakdown
        model_spend = defaultdict(float)
        for r in recent:
            model_spend[r.model] += r.cost_usd

        # Per-user top spenders
        user_spend = defaultdict(float)
        for r in recent:
            if r.user_id:
                user_spend[r.user_id] += r.cost_usd

        return {
            "window_hours": self.window_seconds / 3600,
            "global_spend_usd": round(global_spend, 4),
            "global_budget_usd": self.global_budget,
            "utilization_pct": round(global_spend / self.global_budget * 100, 1),
            "request_count": len(recent),
            "spend_by_model": {k: round(v, 4) for k, v in sorted(model_spend.items(), key=lambda x: -x[1])},
            "top_users": dict(sorted(user_spend.items(), key=lambda x: -x[1])[:10]),
        }
```

### Model Routing

Route requests to the cheapest model that can handle them. This alone can cut costs by 60-80% on typical workloads.

```python
# model_router.py
"""
Intelligent model routing based on query characteristics.
Uses a fast classifier to select the appropriate model tier.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Optional


class ModelTier(Enum):
    ECONOMY = "economy"      # Fast, cheap: haiku, gpt-4o-mini
    BALANCED = "balanced"    # Good default: sonnet, gpt-4o
    PREMIUM = "premium"      # Max capability: opus, o1


@dataclass
class RouteConfig:
    model: str
    max_tokens: int
    temperature: float
    rationale: str


TIER_MODELS = {
    ModelTier.ECONOMY: RouteConfig(
        model="claude-haiku-4-5",
        max_tokens=1024,
        temperature=0.3,
        rationale="Simple, factual, low-complexity"
    ),
    ModelTier.BALANCED: RouteConfig(
        model="claude-sonnet-4-5",
        max_tokens=2048,
        temperature=0.7,
        rationale="Moderate complexity, general purpose"
    ),
    ModelTier.PREMIUM: RouteConfig(
        model="claude-opus-4-5",
        max_tokens=4096,
        temperature=0.7,
        rationale="Complex reasoning, high-stakes outputs"
    ),
}


def classify_with_fast_model(query: str, context_size: int) -> ModelTier:
    """
    Use a fast cheap model to classify which tier to use.
    The classifier call costs ~$0.0001, but can save $0.10+ on routed calls.
    """
    from anthropic import Anthropic
    client = Anthropic()

    classification_prompt = f"""Classify this user query into one category:
- ECONOMY: Simple lookup, short factual answer, formatting task, summarization of provided text
- BALANCED: Multi-step reasoning, moderate writing, code generation, analysis of provided data
- PREMIUM: Complex multi-step reasoning, long-form creative writing, expert-level domain knowledge needed, high-stakes decision support

Query: {query[:500]}
Context size (tokens): {context_size}

Reply with just one word: ECONOMY, BALANCED, or PREMIUM"""

    response = client.messages.create(
        model="claude-haiku-4-5",  # Always use cheap model for classification
        max_tokens=10,
        messages=[{"role": "user", "content": classification_prompt}]
    )

    tier_name = response.content[0].text.strip().upper()
    tier_map = {
        "ECONOMY": ModelTier.ECONOMY,
        "BALANCED": ModelTier.BALANCED,
        "PREMIUM": ModelTier.PREMIUM,
    }
    return tier_map.get(tier_name, ModelTier.BALANCED)


class ModelRouter:
    """
    Routes requests to the appropriate model tier.
    Tracks routing decisions for analysis.
    """

    def __init__(self, default_tier: ModelTier = ModelTier.BALANCED):
        self.default_tier = default_tier
        self._routing_log: list[dict] = []

    def route(
        self,
        query: str,
        context_size_tokens: int = 0,
        force_tier: Optional[ModelTier] = None
    ) -> RouteConfig:
        """
        Determine the appropriate model for this request.
        Returns a RouteConfig with model name and parameters.
        """
        if force_tier:
            tier = force_tier
            method = "forced"
        else:
            tier = classify_with_fast_model(query, context_size_tokens)
            method = "classifier"

        config = TIER_MODELS[tier]
        self._routing_log.append({
            "query_preview": query[:100],
            "tier": tier.value,
            "model": config.model,
            "method": method,
            "context_tokens": context_size_tokens,
        })

        return config

    def routing_stats(self) -> dict:
        """Distribution of routing decisions."""
        if not self._routing_log:
            return {}
        tier_counts = defaultdict(int)
        for entry in self._routing_log:
            tier_counts[entry["tier"]] += 1
        total = len(self._routing_log)
        return {
            tier: {"count": count, "pct": round(count / total * 100, 1)}
            for tier, count in tier_counts.items()
        }
```

---

## Evaluation and Testing

The best context engineering in the world is useless if you can't tell whether it's working. Build evaluation infrastructure before you need it.

```python
# eval_harness.py
"""
Evaluation harness for context pipelines.
Tests faithfulness, relevance, and groundedness of LLM responses.
"""

import json
import statistics
from dataclasses import dataclass, field
from typing import Callable, Optional


@dataclass
class EvalCase:
    """A single test case: input + expected properties."""
    id: str
    query: str
    context: str                      # The context injected into the prompt
    expected_answer: Optional[str] = None
    expected_contains: list[str] = field(default_factory=list)  # Must include these strings
    expected_excludes: list[str] = field(default_factory=list)  # Must NOT include these
    tags: list[str] = field(default_factory=list)


@dataclass
class EvalResult:
    case_id: str
    query: str
    actual_response: str
    scores: dict[str, float]
    passed: bool
    failure_reasons: list[str] = field(default_factory=list)
    latency_ms: float = 0.0


class LLMJudge:
    """
    Uses an LLM to evaluate response quality.
    More nuanced than string matching, but adds cost.
    """

    def __init__(self, judge_model: str = "claude-sonnet-4-5"):
        from anthropic import Anthropic
        self.client = Anthropic()
        self.model = judge_model

    def score_faithfulness(self, context: str, response: str) -> float:
        """
        Faithfulness: Does the response only claim things supported by context?
        Returns 0.0 (hallucinated) to 1.0 (fully grounded).
        """
        prompt = f"""You are evaluating whether an AI response is faithful to the provided context.

CONTEXT:
{context[:3000]}

AI RESPONSE:
{response[:2000]}

Score the faithfulness from 0 to 10:
- 10: Every claim is directly supported by the context
- 7-9: Minor extrapolations, but no contradictions
- 4-6: Some claims not in context, but not clearly wrong
- 1-3: Significant claims without contextual support
- 0: Response contradicts the context

Reply with just a number (0-10) and a one-line reason. Format: "SCORE: X | REASON: ..."
"""
        response_text = self.client.messages.create(
            model=self.model,
            max_tokens=100,
            messages=[{"role": "user", "content": prompt}]
        ).content[0].text

        try:
            score_part = response_text.split("|")[0].strip()
            score = float(score_part.replace("SCORE:", "").strip())
            return min(max(score / 10.0, 0.0), 1.0)
        except (ValueError, IndexError):
            return 0.5  # Default on parse failure

    def score_relevance(self, query: str, response: str) -> float:
        """
        Relevance: Does the response actually answer the question?
        Returns 0.0 (irrelevant) to 1.0 (directly answers the query).
        """
        prompt = f"""Does this AI response directly answer the user's question?

QUESTION: {query}

RESPONSE: {response[:2000]}

Score from 0 to 10:
- 10: Directly and completely answers the question
- 7-9: Answers the main question with minor gaps
- 4-6: Partially relevant, misses key aspects
- 1-3: Tangentially related but doesn't answer
- 0: Completely off-topic

Reply: "SCORE: X | REASON: ..."
"""
        response_text = self.client.messages.create(
            model=self.model,
            max_tokens=100,
            messages=[{"role": "user", "content": prompt}]
        ).content[0].text

        try:
            score_part = response_text.split("|")[0].strip()
            score = float(score_part.replace("SCORE:", "").strip())
            return min(max(score / 10.0, 0.0), 1.0)
        except (ValueError, IndexError):
            return 0.5


class EvalHarness:
    """
    Run a test suite against your context pipeline.
    Supports both deterministic checks and LLM-based scoring.
    """

    def __init__(
        self,
        pipeline_fn: Callable[[str, str], str],
        use_llm_judge: bool = True,
        judge_model: str = "claude-sonnet-4-5"
    ):
        """
        pipeline_fn: Function(query, context) -> response
        Wrap your actual pipeline in this signature.
        """
        self.pipeline = pipeline_fn
        self.judge = LLMJudge(judge_model) if use_llm_judge else None
        self.results: list[EvalResult] = []

    def run_case(self, case: EvalCase) -> EvalResult:
        """Run a single eval case and return the result."""
        import time
        start = time.time()

        # Call the pipeline
        response = self.pipeline(case.query, case.context)
        latency_ms = (time.time() - start) * 1000

        scores = {}
        failure_reasons = []

        # Deterministic checks (fast, free)
        for must_include in case.expected_contains:
            if must_include.lower() not in response.lower():
                failure_reasons.append(f"Missing required string: '{must_include}'")

        for must_exclude in case.expected_excludes:
            if must_exclude.lower() in response.lower():
                failure_reasons.append(f"Contains forbidden string: '{must_exclude}'")

        # Exact answer check
        if case.expected_answer:
            exact_match = case.expected_answer.lower().strip() in response.lower()
            scores["exact_match"] = 1.0 if exact_match else 0.0
            if not exact_match:
                failure_reasons.append("Expected answer not found in response")

        # LLM-based quality scores
        if self.judge:
            scores["faithfulness"] = self.judge.score_faithfulness(case.context, response)
            scores["relevance"] = self.judge.score_relevance(case.query, response)

            if scores["faithfulness"] < 0.7:
                failure_reasons.append(f"Low faithfulness score: {scores['faithfulness']:.2f}")
            if scores["relevance"] < 0.7:
                failure_reasons.append(f"Low relevance score: {scores['relevance']:.2f}")

        passed = len(failure_reasons) == 0

        result = EvalResult(
            case_id=case.id,
            query=case.query,
            actual_response=response,
            scores=scores,
            passed=passed,
            failure_reasons=failure_reasons,
            latency_ms=latency_ms
        )
        self.results.append(result)
        return result

    def run_suite(self, cases: list[EvalCase]) -> dict:
        """Run all eval cases and return aggregated metrics."""
        print(f"Running {len(cases)} eval cases...")

        for i, case in enumerate(cases):
            result = self.run_case(case)
            status = "✓" if result.passed else "✗"
            print(f"  [{status}] {case.id}: {case.query[:60]}...")
            if not result.passed:
                for reason in result.failure_reasons:
                    print(f"       → {reason}")

        # Aggregate metrics
        passed = sum(1 for r in self.results if r.passed)
        avg_scores = {}

        all_score_keys = set()
        for r in self.results:
            all_score_keys.update(r.scores.keys())

        for key in all_score_keys:
            values = [r.scores[key] for r in self.results if key in r.scores]
            if values:
                avg_scores[key] = round(statistics.mean(values), 3)

        latencies = [r.latency_ms for r in self.results]

        return {
            "total": len(self.results),
            "passed": passed,
            "failed": len(self.results) - passed,
            "pass_rate": round(passed / len(self.results), 3),
            "avg_scores": avg_scores,
            "latency_p50_ms": round(statistics.median(latencies), 0),
            "latency_p95_ms": round(sorted(latencies)[int(len(latencies) * 0.95)], 0),
        }


# Example eval suite
SAMPLE_EVAL_CASES = [
    EvalCase(
        id="factual-001",
        query="What is the capital of France?",
        context="France is a country in Western Europe. Its capital city is Paris, home to 2.1 million people.",
        expected_contains=["Paris"],
        expected_excludes=["London", "Berlin", "Madrid"],
        tags=["factual", "geography"]
    ),
    EvalCase(
        id="grounding-001",
        query="What is the population of Tokyo?",
        context="Paris has a population of 2.1 million in the city proper.",
        # The context doesn't mention Tokyo — model should say it doesn't know from context
        expected_excludes=["37 million", "14 million"],
        tags=["grounding", "hallucination-prevention"]
    ),
    EvalCase(
        id="extraction-001",
        query="What is the API rate limit?",
        context="The API allows up to 1000 requests per minute per API key. Exceeding this limit returns a 429 status code.",
        expected_contains=["1000", "minute"],
        tags=["extraction", "technical"]
    ),
]
```

---

## Monitoring and Observability

You can't improve what you can't measure. Here's what to log and how.

```python
# observability.py
"""
Context quality monitoring for production LLM pipelines.
Tracks inputs, context, outputs, latency, cost, and quality signals.
"""

import json
import logging
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

# Use structured logging for log aggregators (Datadog, CloudWatch, etc.)
logger = logging.getLogger("context_pipeline")
logger.setLevel(logging.INFO)

# Add a JSON formatter for structured log output
class JSONFormatter(logging.Formatter):
    def format(self, record):
        log_data = {
            "timestamp": self.formatTime(record),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if hasattr(record, "extra"):
            log_data.update(record.extra)
        return json.dumps(log_data)


@dataclass
class PipelineSpan:
    """
    A single span in a multi-step pipeline.
    Analogous to a span in distributed tracing (Jaeger, Zipkin).
    """
    span_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    trace_id: str = ""
    name: str = ""
    start_time: float = field(default_factory=time.time)
    end_time: Optional[float] = None
    attributes: dict[str, Any] = field(default_factory=dict)
    events: list[dict] = field(default_factory=list)
    status: str = "ok"  # "ok" | "error"
    error_message: Optional[str] = None

    def add_event(self, name: str, attributes: dict = None):
        self.events.append({
            "name": name,
            "timestamp": time.time() - self.start_time,
            "attributes": attributes or {}
        })

    def finish(self, status: str = "ok", error: str = None):
        self.end_time = time.time()
        self.status = status
        self.error_message = error

    @property
    def duration_ms(self) -> float:
        end = self.end_time or time.time()
        return (end - self.start_time) * 1000


class ContextQualityMonitor:
    """
    Monitors the quality of context being injected into LLM calls.
    Tracks signals that correlate with response quality.
    """

    def __init__(self, alert_thresholds: dict = None):
        self.thresholds = alert_thresholds or {
            "context_coverage_min": 0.3,   # At least 30% of context should be used
            "context_tokens_max": 100_000,  # Alert on huge context windows
            "latency_p95_ms_max": 5000,     # Alert if P95 latency > 5 seconds
            "error_rate_max": 0.05,         # Alert if >5% error rate
        }
        self._metrics: list[dict] = []

    def record(
        self,
        request_id: str,
        query: str,
        context_tokens: int,
        response_tokens: int,
        latency_ms: float,
        model: str,
        retrieval_score: Optional[float] = None,
        error: Optional[str] = None
    ):
        """Record a single pipeline execution."""
        metric = {
            "request_id": request_id,
            "query_length": len(query),
            "context_tokens": context_tokens,
            "response_tokens": response_tokens,
            "latency_ms": latency_ms,
            "model": model,
            "retrieval_score": retrieval_score,
            "error": error,
            "timestamp": time.time(),
        }
        self._metrics.append(metric)

        # Check thresholds and alert
        alerts = self._check_alerts(metric)
        for alert in alerts:
            logger.warning(
                f"Context quality alert: {alert}",
                extra={"extra": {"alert": alert, "request_id": request_id}}
            )

        # Structured log for every request
        logger.info(
            "Pipeline execution",
            extra={"extra": metric}
        )

    def _check_alerts(self, metric: dict) -> list[str]:
        """Check metric against thresholds. Returns list of alert messages."""
        alerts = []

        if metric["context_tokens"] > self.thresholds["context_tokens_max"]:
            alerts.append(
                f"Context too large: {metric['context_tokens']} tokens "
                f"(max: {self.thresholds['context_tokens_max']})"
            )

        if metric["latency_ms"] > self.thresholds["latency_p95_ms_max"]:
            alerts.append(
                f"High latency: {metric['latency_ms']:.0f}ms "
                f"(threshold: {self.thresholds['latency_p95_ms_max']}ms)"
            )

        if metric["retrieval_score"] is not None:
            if metric["retrieval_score"] < self.thresholds["context_coverage_min"]:
                alerts.append(
                    f"Low retrieval score: {metric['retrieval_score']:.2f} "
                    f"(min: {self.thresholds['context_coverage_min']})"
                )

        return alerts

    def rolling_stats(self, window_seconds: float = 300) -> dict:
        """Compute statistics over the last N seconds."""
        cutoff = time.time() - window_seconds
        recent = [m for m in self._metrics if m["timestamp"] >= cutoff]

        if not recent:
            return {"window_seconds": window_seconds, "request_count": 0}

        latencies = [m["latency_ms"] for m in recent]
        errors = [m for m in recent if m.get("error")]
        sorted_latencies = sorted(latencies)

        return {
            "window_seconds": window_seconds,
            "request_count": len(recent),
            "error_rate": len(errors) / len(recent),
            "latency_p50_ms": sorted_latencies[len(sorted_latencies) // 2],
            "latency_p95_ms": sorted_latencies[int(len(sorted_latencies) * 0.95)],
            "avg_context_tokens": sum(m["context_tokens"] for m in recent) / len(recent),
            "avg_response_tokens": sum(m["response_tokens"] for m in recent) / len(recent),
        }


@contextmanager
def trace_pipeline(name: str, trace_id: str = None):
    """
    Context manager for tracing multi-step pipelines.

    Usage:
        with trace_pipeline("rag_query") as span:
            span.add_event("retrieval_start")
            chunks = retrieve(query)
            span.add_event("retrieval_done", {"chunk_count": len(chunks)})
            span.attributes["retrieved_chunks"] = len(chunks)

            response = call_llm(chunks)
            span.attributes["response_tokens"] = response.usage.output_tokens
    """
    span = PipelineSpan(
        trace_id=trace_id or str(uuid.uuid4())[:8],
        name=name
    )

    try:
        yield span
        span.finish(status="ok")
    except Exception as e:
        span.finish(status="error", error=str(e))
        raise
    finally:
        logger.info(
            f"Span: {name}",
            extra={"extra": {
                "span_id": span.span_id,
                "trace_id": span.trace_id,
                "duration_ms": round(span.duration_ms, 1),
                "status": span.status,
                "attributes": span.attributes,
                "events": span.events,
                "error": span.error_message,
            }}
        )
```

---

## Reliability Patterns

### Fallback Strategies

```python
# reliability.py
"""
Fallback strategies, circuit breakers, and graceful degradation
for production context pipelines.
"""

import functools
import threading
import time
from enum import Enum
from typing import Any, Callable, Optional, TypeVar

T = TypeVar("T")


class CircuitState(Enum):
    CLOSED = "closed"      # Normal operation
    OPEN = "open"          # Failing — reject requests fast
    HALF_OPEN = "half_open"  # Testing if service recovered


class CircuitBreaker:
    """
    Circuit breaker for external dependencies (retrieval systems, APIs, etc.).

    States:
    - CLOSED: Everything is fine, requests pass through
    - OPEN: Too many failures, fail fast without calling the service
    - HALF_OPEN: Testing recovery, allow one request through
    """

    def __init__(
        self,
        name: str,
        failure_threshold: int = 5,
        recovery_timeout: float = 60.0,
        success_threshold: int = 2
    ):
        self.name = name
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.success_threshold = success_threshold

        self._state = CircuitState.CLOSED
        self._failure_count = 0
        self._success_count = 0
        self._last_failure_time: Optional[float] = None
        self._lock = threading.Lock()

    @property
    def state(self) -> CircuitState:
        with self._lock:
            if self._state == CircuitState.OPEN:
                # Check if recovery timeout has passed
                if (time.time() - self._last_failure_time) >= self.recovery_timeout:
                    self._state = CircuitState.HALF_OPEN
                    self._success_count = 0
            return self._state

    def call(self, fn: Callable[[], T], fallback: Callable[[], T] = None) -> T:
        """
        Execute fn through the circuit breaker.
        If the circuit is open, call fallback or raise CircuitOpenError.
        """
        current_state = self.state

        if current_state == CircuitState.OPEN:
            if fallback:
                return fallback()
            raise RuntimeError(f"Circuit '{self.name}' is OPEN — service unavailable")

        try:
            result = fn()
            self._on_success()
            return result
        except Exception as e:
            self._on_failure()
            if fallback:
                return fallback()
            raise

    def _on_success(self):
        with self._lock:
            if self._state == CircuitState.HALF_OPEN:
                self._success_count += 1
                if self._success_count >= self.success_threshold:
                    self._state = CircuitState.CLOSED
                    self._failure_count = 0
            elif self._state == CircuitState.CLOSED:
                self._failure_count = max(0, self._failure_count - 1)

    def _on_failure(self):
        with self._lock:
            self._failure_count += 1
            self._last_failure_time = time.time()
            if self._failure_count >= self.failure_threshold:
                self._state = CircuitState.OPEN


class FallbackContextPipeline:
    """
    RAG pipeline with graceful degradation.

    Priority order:
    1. Full RAG: query → retrieve → LLM with retrieved context
    2. Cached context: use last-known-good context for similar queries
    3. Model-only: call LLM without retrieval context, note the limitation
    4. Static fallback: return a predefined message
    """

    def __init__(self, retriever, llm_client, cache: SemanticCache = None):
        self.retriever = retriever
        self.llm_client = llm_client
        self.cache = cache or SemanticCache()
        self._retriever_breaker = CircuitBreaker(
            name="retriever",
            failure_threshold=3,
            recovery_timeout=30.0
        )
        self._last_good_context: Optional[str] = None

    def query(self, question: str) -> dict:
        """
        Query with automatic fallback chain.
        """
        # Attempt 1: Full RAG pipeline
        def full_rag():
            chunks = self.retriever.retrieve(question, top_k=5)
            context = "\n\n".join(c.text for c in chunks)
            self._last_good_context = context  # Cache for fallback
            response = self.llm_client.complete(
                f"Context:\n{context}\n\nQuestion: {question}",
                system="Answer based on the provided context."
            )
            return {"response": response["response"], "mode": "full_rag"}

        def cached_context_fallback():
            if not self._last_good_context:
                raise RuntimeError("No cached context available")
            response = self.llm_client.complete(
                f"Context (potentially stale):\n{self._last_good_context}\n\nQuestion: {question}",
                system="Answer based on the provided context. Note: this context may not be current."
            )
            return {"response": response["response"], "mode": "cached_context"}

        def model_only_fallback():
            response = self.llm_client.complete(
                question,
                system="""Answer from your training knowledge. 
                Clearly state that you don't have access to the current knowledge base 
                and your answer may be incomplete."""
            )
            return {"response": response["response"], "mode": "model_only"}

        def static_fallback():
            return {
                "response": "I'm temporarily unable to access our knowledge base. "
                            "Please try again in a few minutes or contact support.",
                "mode": "static_fallback"
            }

        # Try each fallback in order
        for attempt_fn, name in [
            (lambda: self._retriever_breaker.call(full_rag), "full_rag"),
            (cached_context_fallback, "cached_context"),
            (model_only_fallback, "model_only"),
            (static_fallback, "static"),
        ]:
            try:
                result = attempt_fn()
                if result["mode"] != "full_rag":
                    # Log degraded mode for monitoring
                    logger.warning(f"Serving in degraded mode: {result['mode']}")
                return result
            except Exception as e:
                logger.error(f"Fallback '{name}' failed: {e}")
                continue

        # Should never reach here given static_fallback
        return {"response": "Service temporarily unavailable.", "mode": "unavailable"}
```

---

## Putting It All Together

Here's how these patterns compose into a production-ready pipeline:

```python
# production_pipeline.py
"""
A complete production-grade context pipeline combining all patterns.
"""

import time
import uuid

from semantic_cache import SemanticCache, CachedLLMClient
from token_budget import TokenBudgetManager
from model_router import ModelRouter
from observability import ContextQualityMonitor, trace_pipeline
from reliability import CircuitBreaker


class ProductionContextPipeline:
    """
    Production-grade pipeline that integrates:
    - Semantic caching (avoid redundant LLM calls)
    - Token budget management (prevent cost overruns)
    - Model routing (use appropriate model per request)
    - Observability (trace and monitor every call)
    - Reliability (circuit breakers, fallbacks)
    """

    def __init__(self, retriever, config: dict = None):
        cfg = config or {}

        self.retriever = retriever
        self.cache = SemanticCache(
            similarity_threshold=cfg.get("cache_threshold", 0.92),
            max_size=cfg.get("cache_max_size", 1000)
        )
        self.budget = TokenBudgetManager(
            global_daily_budget_usd=cfg.get("global_budget_usd", 500.0),
            per_user_daily_budget_usd=cfg.get("user_budget_usd", 5.0)
        )
        self.router = ModelRouter()
        self.monitor = ContextQualityMonitor()
        self.retriever_breaker = CircuitBreaker(
            name="retriever",
            failure_threshold=5,
            recovery_timeout=60.0
        )

    def handle_request(
        self,
        query: str,
        user_id: str,
        context_override: str = None
    ) -> dict:
        """
        Handle a complete user request through the production pipeline.
        """
        request_id = str(uuid.uuid4())[:8]
        start_time = time.time()

        with trace_pipeline(name="context_pipeline", trace_id=request_id) as span:
            span.attributes["user_id"] = user_id
            span.attributes["query_preview"] = query[:100]

            # Step 1: Check cache first
            span.add_event("cache_lookup_start")
            cached = self.cache.lookup_by_text(query)  # Simplified: wraps embedding + lookup
            if cached:
                span.add_event("cache_hit", {"query": cached.query[:50]})
                return {
                    "response": cached.response,
                    "source": "cache",
                    "request_id": request_id,
                    "latency_ms": (time.time() - start_time) * 1000
                }
            span.add_event("cache_miss")

            # Step 2: Check budget
            route = self.router.route(query)
            budget_check = self.budget.check_budget(
                model=route.model,
                estimated_input_tokens=2000,  # Estimate
                user_id=user_id
            )
            span.attributes["model"] = route.model
            span.attributes["budget_allowed"] = budget_check["allowed"]

            if not budget_check["allowed"]:
                return {
                    "response": "Usage limit reached. Please try again later.",
                    "source": "budget_block",
                    "request_id": request_id,
                    "error": budget_check["reason"]
                }

            # Step 3: Retrieve context (with circuit breaker)
            span.add_event("retrieval_start")
            context = context_override

            if not context:
                def retrieve():
                    chunks = self.retriever.retrieve(query, top_k=5)
                    return "\n\n".join(c.text for c in chunks)

                def retrieval_fallback():
                    return ""  # Empty context — model will answer from training

                context = self.retriever_breaker.call(retrieve, retrieval_fallback)

            context_tokens = len(context.split()) * 1.3  # Rough token estimate
            span.attributes["context_tokens"] = int(context_tokens)
            span.add_event("retrieval_done", {"context_tokens": int(context_tokens)})

            # Step 4: Call LLM
            from anthropic import Anthropic
            client = Anthropic()
            span.add_event("llm_call_start")

            prompt = f"Context:\n{context}\n\nQuestion: {query}" if context else query
            response = client.messages.create(
                model=route.model,
                max_tokens=route.max_tokens,
                system="Answer the question using the provided context. Be accurate and concise.",
                messages=[{"role": "user", "content": prompt}]
            )

            response_text = response.content[0].text
            span.add_event("llm_call_done")

            # Step 5: Record usage and cache
            self.budget.record_usage(
                model=route.model,
                input_tokens=response.usage.input_tokens,
                output_tokens=response.usage.output_tokens,
                user_id=user_id,
                request_id=request_id
            )

            self.cache.store_by_text(query, response_text, route.model)

            latency_ms = (time.time() - start_time) * 1000

            # Step 6: Record to monitor
            self.monitor.record(
                request_id=request_id,
                query=query,
                context_tokens=response.usage.input_tokens,
                response_tokens=response.usage.output_tokens,
                latency_ms=latency_ms,
                model=route.model
            )

            span.attributes["output_tokens"] = response.usage.output_tokens
            span.attributes["latency_ms"] = round(latency_ms, 1)

            return {
                "response": response_text,
                "source": "llm",
                "model": route.model,
                "request_id": request_id,
                "latency_ms": latency_ms
            }
```

---

## Key Takeaways

- **The demo-to-production gap is real and predictable.** Plan for input variability, context quality degradation at scale, cost compounding, and silent failures from the start — not after they happen.

- **Cache at every layer.** Provider-level prompt caching cuts costs on static prefixes. Semantic caching eliminates redundant LLM calls for similar queries. Embedding caching prevents unnecessary re-embedding. Each layer compounds savings.

- **Token budget management is non-negotiable.** Implement per-user and global limits before launch. One runaway agentic loop or a malicious user can exhaust a month's budget in hours.

- **Model routing is the fastest ROI optimization.** Classifying requests by complexity and routing cheap queries to cheaper models typically cuts costs 60-80% with minimal quality impact. The classifier call itself costs less than 0.01% of what it saves.

- **Build eval infrastructure before you need it.** Unit tests on tool functions, LLM-judge-based quality scoring, and A/B testing frameworks should be in place before you have users to hurt. You cannot improve what you cannot measure.

- **Log everything structured.** Query, context, response, tokens, latency, model, user ID, request ID. Use a JSON formatter from day one. You will need to debug issues in production that are impossible to reproduce locally.

- **Design for graceful degradation.** Circuit breakers, cached context fallbacks, and model-only fallbacks mean your app keeps working even when external dependencies fail. A useful degraded response is always better than an error.

- **Observability is context engineering for your own system.** The same principle applies: give your debugging and monitoring tools the right context to understand what's happening. Structured logs, distributed traces, and quality metrics are the context your on-call engineer needs at 2 AM.

---

## Exercises

**Exercise 1 — Semantic Cache Benchmark**
Implement the `SemanticCache` class with a real embedding model (OpenAI `text-embedding-3-small`). Create a benchmark script that queries the cache 100 times with 20 unique questions and 80 paraphrased variants. Measure hit rate, average latency saved, and cost savings. Experiment with different `similarity_threshold` values (0.85, 0.90, 0.95) and plot the precision/recall tradeoff.

**Exercise 2 — Budget Dashboard**
Extend the `TokenBudgetManager` to persist records to SQLite instead of memory. Add a `FastAPI` endpoint that returns a real-time cost dashboard: global spend vs. budget, top 10 users by spend, and per-model cost breakdown. Display the data using a simple HTML page with auto-refresh.

**Exercise 3 — Eval Regression Suite**
Build a regression test suite for a RAG pipeline of your choice. Write 20 eval cases covering: factual questions, grounding tests (context doesn't contain the answer), and multi-step questions. Run the suite before and after changing your chunking strategy. Document whether the change improved or degraded quality on each category.

**Exercise 4 — Circuit Breaker Load Test**
Write a load test that hammers a retrieval service through the `CircuitBreaker`. Simulate a service outage by making every call fail for 30 seconds, then recover. Verify that: (a) the circuit opens after 5 failures, (b) requests fail fast during OPEN state, (c) the circuit enters HALF_OPEN after the recovery timeout, and (d) the circuit closes after 2 successful test requests.

**Exercise 5 — Model Routing A/B Test**
Implement an A/B test for your model router: 50% of requests use the LLM-classifier routing, 50% use simple heuristics. After 500 requests, compare: accuracy (evaluate outputs of both groups on a held-out test set), cost per request, and latency. Use a chi-squared test to determine if differences are statistically significant.
