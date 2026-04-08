# Chapter 01: Foundations — How LLMs Process Context

> **The Complete Guide to Context Engineering for AI Applications**
> Chapter 01 of 10

---

## What You'll Learn

```
┌─────────────────────────────────────────────────────────────────┐
│  In this chapter you will:                                      │
│                                                                 │
│  • Understand how LLMs convert text into tokens                 │
│  • Learn how attention mechanisms process context               │
│  • See why context position matters (lost-in-the-middle)        │
│  • Compare context window sizes across major models             │
│  • Calculate token costs and build a cost estimator             │
│  • Run hands-on experiments with tiktoken                       │
└─────────────────────────────────────────────────────────────────┘
```

---

## Table of Contents

1. [How LLMs Process Context](#1-how-llms-process-context)
2. [Tokens: The Currency of Context](#2-tokens-the-currency-of-context)
3. [Attention: Why Position Matters](#3-attention-why-position-matters)
4. [The Lost-in-the-Middle Problem](#4-the-lost-in-the-middle-problem)
5. [Context Window Sizes Across Models](#5-context-window-sizes-across-models)
6. [Token Economics](#6-token-economics)
7. [The Information Density Principle](#7-the-information-density-principle)
8. [Hands-On: Tokenizer Exploration with tiktoken](#8-hands-on-tokenizer-exploration-with-tiktoken)
9. [Hands-On: Context Usage and Cost Estimation](#9-hands-on-context-usage-and-cost-estimation)
10. [Key Takeaways](#10-key-takeaways)

---

## 1. How LLMs Process Context

Before you can engineer context well, you need a working mental model of what happens to your text after you send it to the API. You don't need to understand the math deeply — but you do need to understand the *mechanics* well enough to make good engineering decisions.

Here's the high-level pipeline:

```
Your Text String
       │
       ▼
┌─────────────────┐
│   Tokenizer     │  Splits text into tokens (subwords, not words)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Token IDs      │  Each token becomes an integer ID
│  [15496, 11,    │  from the model's vocabulary
│   262, 2128...] │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Embeddings     │  Each ID maps to a dense vector (e.g., 768 dims)
│  [[0.2, -0.1,   │  capturing semantic meaning
│    0.8, ...]]   │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Transformer    │  Stacked attention layers process all tokens
│  Attention      │  simultaneously, building contextual representations
│  Layers         │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Next Token     │  Model outputs a probability distribution
│  Prediction     │  over its vocabulary; highest prob token is selected
└────────┬────────┘
         │
         ▼
    Next Token → decoded back to text → appended → repeat
```

The key insight: **the model processes your entire context in parallel** (during the "prefill" phase), then generates tokens one at a time. Every token you put in context affects how every other token is interpreted — this is what makes the ordering and composition of your context so impactful.

---

## 2. Tokens: The Currency of Context

Tokens are not words. They're subword units that the model's vocabulary was trained on. Understanding tokenization prevents a lot of common mistakes.

### What a Token Actually Is

```
Text:    "context engineering"
Tokens:  ["context", " engineering"]
IDs:     [2671, 11478]

Text:    "unhelpful"
Tokens:  ["unh", "elpful"]
IDs:     [84234, 25101]

Text:    "GPT-4o"
Tokens:  ["G", "PT", "-", "4", "o"]
IDs:     [38, 2898, 12, 19, 78]

Text:    "    " (4 spaces)
Tokens:  ["    "]
IDs:     [220, 220]    # 2 tokens — not 1!
```

### Rules of Thumb for Estimating Token Counts

| Content Type | Approximate Ratio |
|---|---|
| English prose | ~1 token per 0.75 words, or ~4 characters per token |
| Python code | ~1 token per 3–4 characters (identifiers split more) |
| JSON data | ~1 token per 3 characters (lots of punctuation) |
| Markdown | Similar to prose, but headers/fences add tokens |
| URL strings | ~1 token per 2 characters (slashes and dots split) |
| Numbers | 1–3 tokens per number (multi-digit numbers split) |

**Practical consequence:** Your mental estimate of "this is short" can be way off. A JSON response with deeply nested keys can be 50% more tokens than the equivalent prose summary of the same data. This matters a lot when you're managing token budgets.

---

## 3. Attention: Why Position Matters

The "attention mechanism" in transformers is how the model figures out which parts of the context are relevant to each other. Here's an intuitive explanation:

```
Context: "The bank can guarantee deposits will eventually cover future tuition costs."

           bank  can  guarantee  deposits  cover  tuition
           ┌──────────────────────────────────────────┐
  bank     │ 1.0  0.3    0.4       0.8      0.2   0.1 │
  can      │ 0.3  1.0    0.5       0.2      0.3   0.1 │
  deposits │ 0.8  0.2    0.3       1.0      0.4   0.2 │
  cover    │ 0.2  0.3    0.2       0.4      1.0   0.6 │
  tuition  │ 0.1  0.1    0.1       0.2      0.6   1.0 │
           └──────────────────────────────────────────┘
               Attention weights (simplified)
```

Each token "attends to" other tokens to understand its meaning in context. "bank" attends heavily to "deposits" (financial meaning, not riverbank). This is how the model disambiguates.

### What This Means for Context Engineering

1. **Every token attends to every other token.** This is O(n²) in sequence length — which is why longer contexts are more expensive and slower.

2. **The model's attention is finite.** When you pack a context with irrelevant information, the model's attention is divided across more tokens, including many that don't help answer the question. Signal gets diluted.

3. **Recency and primacy effects exist.** Research consistently shows that models pay more attention to content at the beginning (system prompt) and end (most recent message) of the context window.

---

## 4. The Lost-in-the-Middle Problem

This is one of the most practically important findings in LLM research, and it directly informs context engineering decisions.

In a 2023 paper titled *"Lost in the Middle: How Language Models Use Long Contexts"* (Liu et al., 2023), researchers found that model performance degrades significantly when critical information is placed in the **middle** of a long context window.

```
Performance when the relevant document is placed at different positions:

100% ┤
 90% ┤ ████
 80% ┤ ████                                           ████
 70% ┤ ████                                           ████
 60% ┤ ████                                           ████
 50% ┤ ████         ░░░░                              ████
 40% ┤ ████         ░░░░    ░░░░                      ████
 30% ┤ ████         ░░░░    ░░░░    ░░░░              ████
 20% ┤ ████         ░░░░    ░░░░    ░░░░    ░░░░      ████
 10% ┤ ████         ░░░░    ░░░░    ░░░░    ░░░░      ████
  0% ┼─────────────────────────────────────────────────────
     Start       25%     50%     75%     End of context
                  Position of relevant information

████ = High attention/recall
░░░░ = Degraded attention/recall
```

### Why This Happens

The model's attention patterns have an inherent bias toward:
1. **Primacy** — tokens at the very start of context (strong positional encoding signal)
2. **Recency** — tokens at the very end (they attend to the query most directly)

Tokens in the middle of a very long context compete with thousands of others for attention "budget" and tend to get underweighted.

### Context Engineering Implications

This finding directly shapes how you should structure context:

```python
# WRONG: Important info buried in the middle
context = f"""
{500_tokens_of_preamble}
{CRITICAL_INSTRUCTIONS}       # ← Will be ignored
{2000_tokens_of_background}
{user_question}
"""

# RIGHT: Critical info at the boundaries
context = f"""
{CRITICAL_INSTRUCTIONS}       # ← At the start (primacy)
{background_context}
{user_question}
{REMINDER_OF_KEY_CONSTRAINTS}  # ← At the end (recency)
"""
```

**Practical rule:** Put your most important instructions at the top of the system prompt AND reinforce them at the end of the user message. Never bury critical constraints in the middle of a long context.

---

## 5. Context Window Sizes Across Models

Here's a current comparison of major model context windows (as of 2024–2025):

| Model | Context Window | Notes |
|-------|---------------|-------|
| GPT-4o | 128,000 tokens | ~96K words; full window supported |
| GPT-4o mini | 128,000 tokens | Same window as 4o, lower cost |
| GPT-4 Turbo | 128,000 tokens | Legacy; 4o preferred |
| o1 / o1-mini | 128,000 tokens | Reasoning tokens reduce effective context |
| o3 / o3-mini | 200,000 tokens | Latest OpenAI reasoning models |
| Claude 3.5 Sonnet | 200,000 tokens | ~150K words; excellent long-context recall |
| Claude 3.5 Haiku | 200,000 tokens | Fast, low-cost, same window |
| Claude 3 Opus | 200,000 tokens | Highest capability in Claude 3 family |
| Gemini 1.5 Pro | 1,000,000 tokens | ~750K words; needle-in-haystack capable |
| Gemini 1.5 Flash | 1,000,000 tokens | Fast, cost-efficient 1M window |
| Gemini 2.0 Flash | 1,000,000 tokens | Latest Gemini; multimodal |
| Llama 3.1 405B | 128,000 tokens | Open weights; self-hostable |
| Llama 3.3 70B | 128,000 tokens | Strong open-source option |
| Mistral Large | 128,000 tokens | European; GDPR-friendly option |
| Command R+ | 128,000 tokens | Cohere; strong RAG performance |

### What These Numbers Mean in Practice

```
1 token ≈ 4 characters ≈ 0.75 words

128,000 tokens ≈
  • 96,000 words
  • A 300-page novel
  • 2,500 lines of Python code
  • 2 hours of meeting transcripts

200,000 tokens ≈
  • 150,000 words
  • A 500-page textbook
  • 4,000 lines of Python code

1,000,000 tokens ≈
  • 750,000 words
  • An entire codebase
  • A year of daily meeting transcripts
```

### Bigger Isn't Always Better

Having a 1M token window doesn't mean you should use 1M tokens. Larger contexts have real costs:

1. **Latency** — time-to-first-token scales with context length
2. **Cost** — you pay for every input token, every call
3. **Lost-in-the-middle** — recall degrades as context grows
4. **Distraction** — irrelevant information dilutes the signal

The right approach: use the **minimum context required** to achieve the desired output quality.

---

## 6. Token Economics

Token costs vary dramatically across models and providers. Understanding the economics shapes your context engineering decisions.

### Current Pricing Reference (as of early 2025)

| Model | Input (per 1M tokens) | Output (per 1M tokens) |
|-------|----------------------|------------------------|
| GPT-4o | $2.50 | $10.00 |
| GPT-4o mini | $0.15 | $0.60 |
| o3-mini | $1.10 | $4.40 |
| Claude 3.5 Sonnet | $3.00 | $15.00 |
| Claude 3.5 Haiku | $0.80 | $4.00 |
| Gemini 1.5 Pro | $1.25 | $5.00 |
| Gemini 1.5 Flash | $0.075 | $0.30 |

*Prices change frequently — always check the provider's current pricing page.*

### The Economics of Context Engineering

Consider a production app making 100,000 API calls per day:

```
Scenario A: Naive (large, unoptimized context)
  Input tokens per call:  8,000
  Model: GPT-4o ($2.50/1M)
  Daily input cost: 100,000 × 8,000 × $2.50 / 1,000,000 = $2,000/day
  Monthly: ~$60,000

Scenario B: Engineered (precise, compressed context)
  Input tokens per call:  2,000 (4x reduction via compression + selection)
  Model: GPT-4o ($2.50/1M)  
  Daily input cost: 100,000 × 2,000 × $2.50 / 1,000,000 = $500/day
  Monthly: ~$15,000

Savings: $45,000/month — just from better context engineering.
```

And the engineered version usually produces *better* outputs, because the model isn't distracted by irrelevant tokens.

---

## 7. The Information Density Principle

The most important principle in this entire guide:

> **Maximize the signal-to-noise ratio of your context.**

Every token in your context window is real estate. The question to ask for every element you're considering including is:

*"Does this token increase the probability of a correct, useful response — or does it dilute it?"*

### What Adds Signal

- System prompt instructions that are specific and unambiguous
- The exact document or data that answers the question
- A well-chosen few-shot example that demonstrates the desired format
- Tool results that contain the answer
- Conversation history that establishes necessary state

### What Adds Noise

- Verbose preamble that restates obvious things
- Full documents when only a paragraph is relevant
- Old conversation history that isn't relevant to the current question
- Redundant instructions that repeat what was already said
- Raw data dumps when a structured summary would serve better
- Excessive caveats and disclaimers

### Measuring Information Density

One rough proxy: if you removed an element from your context and the model's output quality didn't change, that element was noise. If quality degraded, it was signal.

A more rigorous approach is **ablation testing**:

```python
# ablation_test.py
"""
Test which context elements actually improve output quality
by systematically removing each one and measuring the impact.
"""

from dataclasses import dataclass
from typing import Callable

@dataclass
class ContextElement:
    name: str
    content: str
    required: bool = False

def build_context(elements: list[ContextElement]) -> str:
    return "\n\n".join(e.content for e in elements if e.content)

def evaluate_response(response: str, ground_truth: str) -> float:
    """
    Simple word-overlap scoring (use a real metric in production,
    e.g., ROUGE, BERTScore, or an LLM-as-judge evaluation).
    """
    response_words = set(response.lower().split())
    truth_words = set(ground_truth.lower().split())
    if not truth_words:
        return 0.0
    return len(response_words & truth_words) / len(truth_words)

def ablation_study(
    elements: list[ContextElement],
    query_fn: Callable[[str], str],
    ground_truth: str,
) -> dict[str, float]:
    """
    For each non-required element, test the impact of removing it.
    Returns a dict mapping element name → quality score drop when removed.
    """
    # Baseline with all elements
    full_context = build_context(elements)
    baseline_response = query_fn(full_context)
    baseline_score = evaluate_response(baseline_response, ground_truth)
    
    results = {}
    
    for i, element in enumerate(elements):
        if element.required:
            continue
            
        # Build context without this element
        reduced_elements = [e for j, e in enumerate(elements) if j != i]
        reduced_context = build_context(reduced_elements)
        reduced_response = query_fn(reduced_context)
        reduced_score = evaluate_response(reduced_response, ground_truth)
        
        impact = baseline_score - reduced_score
        results[element.name] = impact
        
        print(f"Removing '{element.name}': score {baseline_score:.2f} → "
              f"{reduced_score:.2f} (impact: {impact:+.2f})")
    
    print(f"\nBaseline score: {baseline_score:.2f}")
    print(f"Most valuable element: {max(results, key=results.get)}")
    print(f"Least valuable element: {min(results, key=results.get)}")
    
    return results
```

---

## 8. Hands-On: Tokenizer Exploration with tiktoken

`tiktoken` is OpenAI's tokenizer library. It lets you see exactly how your text will be tokenized before sending it to the API — which is invaluable for debugging and optimizing context.

```python
# tokenizer_exploration.py
"""
Hands-on exploration of how tiktoken tokenizes different types of content.
Run this to build intuition about token counts for your specific use case.
"""

import tiktoken

# ─────────────────────────────────────────────────────────────────
# Setup: Load the encoding for GPT-4o / GPT-4 / GPT-3.5
# ─────────────────────────────────────────────────────────────────
# "cl100k_base" is used by GPT-4, GPT-3.5-turbo, and text-embedding-ada-002
# "o200k_base" is used by GPT-4o and GPT-4o-mini
enc = tiktoken.get_encoding("o200k_base")

def tokenize_and_show(text: str, label: str = "") -> list[int]:
    """Tokenize text and print a visualization."""
    tokens = enc.encode(text)
    token_strings = [enc.decode([t]) for t in tokens]
    
    print(f"\n{'─' * 50}")
    if label:
        print(f"  {label}")
    print(f"{'─' * 50}")
    print(f"  Text: {repr(text[:80])}{'...' if len(text) > 80 else ''}")
    print(f"  Token count: {len(tokens)}")
    print(f"  Tokens: {token_strings}")
    print(f"  IDs:    {tokens}")
    return tokens

# ─────────────────────────────────────────────────────────────────
# Experiment 1: Different content types
# ─────────────────────────────────────────────────────────────────
print("=" * 50)
print("EXPERIMENT 1: Content type comparison")
print("=" * 50)

samples = [
    ("English prose", "The quick brown fox jumps over the lazy dog."),
    ("Python code", "def fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)"),
    ("JSON data", '{"user_id": 12345, "email": "alice@example.com", "status": "active"}'),
    ("Markdown", "## Chapter 1\n\nThis is a **bold** statement with a [link](https://example.com)."),
    ("URL", "https://api.example.com/v1/users/12345/orders?status=pending&limit=50"),
    ("Repeated spaces", "    " * 10),  # 40 spaces — not 40 tokens!
    ("Numbers", "1234567890 3.14159265 $1,234.56"),
]

for label, text in samples:
    tokens = tokenize_and_show(text, label)
    chars_per_token = len(text) / len(tokens) if tokens else 0
    print(f"  Chars/token ratio: {chars_per_token:.1f}")

# ─────────────────────────────────────────────────────────────────
# Experiment 2: Why whitespace formatting costs tokens
# ─────────────────────────────────────────────────────────────────
print("\n" + "=" * 50)
print("EXPERIMENT 2: Formatting cost")
print("=" * 50)

user_data = {"name": "Alice", "email": "alice@example.com", "role": "admin"}

import json

compact_json = json.dumps(user_data)
pretty_json = json.dumps(user_data, indent=2)

tokenize_and_show(compact_json, "Compact JSON")
tokenize_and_show(pretty_json, "Pretty-printed JSON")

print("\n  Lesson: pretty-printing JSON adds ~20-40% more tokens for nested structures.")
print("  In prompts that include lots of data, prefer compact formats.")

# ─────────────────────────────────────────────────────────────────
# Experiment 3: Chat message overhead
# ─────────────────────────────────────────────────────────────────
print("\n" + "=" * 50)
print("EXPERIMENT 3: Chat message token overhead")
print("=" * 50)

def count_chat_tokens(messages: list[dict]) -> int:
    """
    Count tokens for a chat completion request.
    Each message has a fixed overhead of 3 tokens for formatting,
    plus 1 token for the "assistant" reply primer.
    Source: https://platform.openai.com/docs/guides/text-generation
    """
    num_tokens = 3  # Every reply is primed with <|start|>assistant<|message|>
    for message in messages:
        num_tokens += 4  # Every message: <|start|>{role/name}\n{content}<|end|>\n
        for key, value in message.items():
            num_tokens += len(enc.encode(value))
            if key == "name":  # If there's a name, the role is omitted
                num_tokens -= 1
    return num_tokens

messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "What is the capital of France?"},
]

token_count = count_chat_tokens(messages)
content_only = sum(len(enc.encode(m["content"])) for m in messages)

print(f"\n  Content tokens only: {content_only}")
print(f"  Total with message overhead: {token_count}")
print(f"  Overhead: {token_count - content_only} tokens ({(token_count - content_only) / token_count:.0%} of total)")
print("\n  Lesson: Chat format overhead is small but real. For many short turns,")
print("  overhead can be 10-15% of your total token usage.")

# ─────────────────────────────────────────────────────────────────
# Experiment 4: Truncation strategies
# ─────────────────────────────────────────────────────────────────
print("\n" + "=" * 50)
print("EXPERIMENT 4: Smart truncation")
print("=" * 50)

def truncate_to_token_limit(text: str, max_tokens: int, encoding_name: str = "o200k_base") -> str:
    """
    Truncate text to fit within a token budget.
    Truncates at a sentence boundary when possible.
    """
    enc = tiktoken.get_encoding(encoding_name)
    tokens = enc.encode(text)
    
    if len(tokens) <= max_tokens:
        return text  # Already fits
    
    # Truncate tokens and decode
    truncated_tokens = tokens[:max_tokens]
    truncated_text = enc.decode(truncated_tokens)
    
    # Try to end at a sentence boundary
    last_period = truncated_text.rfind(". ")
    if last_period > len(truncated_text) * 0.7:  # Don't truncate too aggressively
        truncated_text = truncated_text[:last_period + 1]
    
    return truncated_text + " [truncated]"

long_text = "The context engineering guide covers four main patterns. " * 30
truncated = truncate_to_token_limit(long_text, max_tokens=50)
original_tokens = len(enc.encode(long_text))
truncated_tokens = len(enc.encode(truncated))

print(f"\n  Original: {original_tokens} tokens")
print(f"  Truncated: {truncated_tokens} tokens")
print(f"  Result: {repr(truncated[:100])}...")
```

### Running the Tokenizer Exploration

```bash
pip install tiktoken
python tokenizer_exploration.py
```

**Key insights this experiment will reveal:**
- JSON is token-expensive — compact > pretty for prompt data
- URLs are very token-expensive (slashes and dots create many splits)
- Python code is moderately token-expensive due to identifiers
- Message overhead is small but real in high-frequency applications

---

## 9. Hands-On: Context Usage and Cost Estimation

Here's a production-ready utility for tracking context usage and estimating API costs:

```python
# context_tracker.py
"""
A utility class for tracking token usage and estimating costs
before and after API calls. Use this in development to understand
the cost profile of your prompts.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional
import tiktoken

# ─────────────────────────────────────────────────────────────────
# Pricing (USD per 1M tokens) — update as prices change
# ─────────────────────────────────────────────────────────────────
MODEL_PRICING = {
    "gpt-4o": {"input": 2.50, "output": 10.00},
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4-turbo": {"input": 10.00, "output": 30.00},
    "claude-3-5-sonnet-20241022": {"input": 3.00, "output": 15.00},
    "claude-3-5-haiku-20241022": {"input": 0.80, "output": 4.00},
    "gemini-1.5-pro": {"input": 1.25, "output": 5.00},
    "gemini-1.5-flash": {"input": 0.075, "output": 0.30},
}

# Encodings used by each model family
MODEL_ENCODINGS = {
    "gpt-4o": "o200k_base",
    "gpt-4o-mini": "o200k_base",
    "gpt-4-turbo": "cl100k_base",
    "gpt-4": "cl100k_base",
    "gpt-3.5-turbo": "cl100k_base",
}


@dataclass
class TokenUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = "gpt-4o"
    latency_ms: float = 0.0
    
    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens
    
    @property
    def input_cost_usd(self) -> float:
        pricing = MODEL_PRICING.get(self.model, {"input": 0, "output": 0})
        return (self.input_tokens / 1_000_000) * pricing["input"]
    
    @property
    def output_cost_usd(self) -> float:
        pricing = MODEL_PRICING.get(self.model, {"input": 0, "output": 0})
        return (self.output_tokens / 1_000_000) * pricing["output"]
    
    @property
    def total_cost_usd(self) -> float:
        return self.input_cost_usd + self.output_cost_usd
    
    def __str__(self) -> str:
        return (
            f"Tokens: {self.input_tokens} in / {self.output_tokens} out "
            f"({self.total_tokens} total) | "
            f"Cost: ${self.total_cost_usd:.6f} | "
            f"Latency: {self.latency_ms:.0f}ms"
        )


@dataclass
class ContextBudget:
    """Manage a token budget for context assembly."""
    model: str
    max_tokens: int
    reserved_output: int = 1000  # Tokens reserved for model output
    
    _allocated: dict[str, int] = field(default_factory=dict)
    
    @property
    def input_budget(self) -> int:
        return self.max_tokens - self.reserved_output
    
    @property
    def used_tokens(self) -> int:
        return sum(self._allocated.values())
    
    @property
    def remaining_tokens(self) -> int:
        return self.input_budget - self.used_tokens
    
    @property
    def utilization_pct(self) -> float:
        return (self.used_tokens / self.input_budget) * 100
    
    def allocate(self, name: str, content: str) -> bool:
        """
        Try to allocate tokens for a context element.
        Returns True if it fits, False if budget exceeded.
        """
        enc_name = MODEL_ENCODINGS.get(self.model, "cl100k_base")
        enc = tiktoken.get_encoding(enc_name)
        token_count = len(enc.encode(content))
        
        if token_count > self.remaining_tokens:
            print(f"  ⚠ Cannot allocate '{name}': needs {token_count} tokens, "
                  f"only {self.remaining_tokens} remaining")
            return False
        
        self._allocated[name] = token_count
        return True
    
    def report(self) -> str:
        lines = [
            f"Context Budget Report ({self.model})",
            f"{'─' * 40}",
            f"Max tokens:      {self.max_tokens:>8,}",
            f"Output reserved: {self.reserved_output:>8,}",
            f"Input budget:    {self.input_budget:>8,}",
            f"{'─' * 40}",
        ]
        
        for name, count in self._allocated.items():
            pct = (count / self.input_budget) * 100
            bar = "█" * int(pct / 2) + "░" * (50 - int(pct / 2))
            lines.append(f"  {name:<20} {count:>6,} tokens ({pct:4.1f}%)")
        
        lines.extend([
            f"{'─' * 40}",
            f"  {'TOTAL':<20} {self.used_tokens:>6,} tokens ({self.utilization_pct:4.1f}%)",
            f"  {'REMAINING':<20} {self.remaining_tokens:>6,} tokens",
        ])
        
        return "\n".join(lines)


class CostTracker:
    """Accumulate token usage across multiple API calls."""
    
    def __init__(self, model: str = "gpt-4o"):
        self.model = model
        self.calls: list[TokenUsage] = []
    
    def record(self, input_tokens: int, output_tokens: int, latency_ms: float = 0):
        usage = TokenUsage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            model=self.model,
            latency_ms=latency_ms,
        )
        self.calls.append(usage)
        return usage
    
    def from_openai_response(self, response, latency_ms: float = 0) -> TokenUsage:
        """Record usage from an OpenAI response object."""
        return self.record(
            input_tokens=response.usage.prompt_tokens,
            output_tokens=response.usage.completion_tokens,
            latency_ms=latency_ms,
        )
    
    @property
    def total_input_tokens(self) -> int:
        return sum(c.input_tokens for c in self.calls)
    
    @property
    def total_output_tokens(self) -> int:
        return sum(c.output_tokens for c in self.calls)
    
    @property
    def total_cost_usd(self) -> float:
        return sum(c.total_cost_usd for c in self.calls)
    
    def project_monthly_cost(self, calls_per_day: int) -> float:
        """Estimate monthly cost based on average call cost and volume."""
        if not self.calls:
            return 0.0
        avg_cost = self.total_cost_usd / len(self.calls)
        return avg_cost * calls_per_day * 30
    
    def summary(self) -> str:
        if not self.calls:
            return "No calls recorded."
        
        avg_input = self.total_input_tokens / len(self.calls)
        avg_output = self.total_output_tokens / len(self.calls)
        avg_latency = sum(c.latency_ms for c in self.calls) / len(self.calls)
        
        return (
            f"CostTracker Summary ({self.model})\n"
            f"{'─' * 40}\n"
            f"Total calls:       {len(self.calls):>8,}\n"
            f"Total input tok:   {self.total_input_tokens:>8,}\n"
            f"Total output tok:  {self.total_output_tokens:>8,}\n"
            f"Total cost:        ${self.total_cost_usd:>10.4f}\n"
            f"Avg input/call:    {avg_input:>8.0f}\n"
            f"Avg output/call:   {avg_output:>8.0f}\n"
            f"Avg latency:       {avg_latency:>8.0f}ms\n"
            f"{'─' * 40}\n"
            f"Projected at 10K calls/day: ${self.project_monthly_cost(10_000):>8,.2f}/mo\n"
            f"Projected at 100K calls/day: ${self.project_monthly_cost(100_000):>8,.2f}/mo"
        )


# ─────────────────────────────────────────────────────────────────
# Demo usage
# ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Demo: Token budget management
    print("=" * 50)
    print("DEMO: Token Budget Management")
    print("=" * 50)
    
    budget = ContextBudget(model="gpt-4o", max_tokens=128_000, reserved_output=2_000)
    
    # Simulate allocating different context elements
    elements = {
        "system_prompt": "You are a helpful customer service agent for Acme Corp...\n" * 20,
        "user_profile": '{"name": "Alice", "tier": "premium", "issues": 3}\n' * 10,
        "retrieved_docs": "Help Article: Refund Policy\n" * 200,
        "conversation_history": "User: I need help\nAssistant: Sure!\n" * 50,
        "current_message": "I want to return my order from last week.",
    }
    
    for name, content in elements.items():
        budget.allocate(name, content)
    
    print(budget.report())
    
    # Demo: Cost tracking
    print("\n" + "=" * 50)
    print("DEMO: Cost Tracking")
    print("=" * 50)
    
    tracker = CostTracker(model="gpt-4o-mini")
    
    # Simulate 5 API calls with typical usage patterns
    import random
    random.seed(42)
    for i in range(5):
        tracker.record(
            input_tokens=random.randint(500, 2000),
            output_tokens=random.randint(100, 500),
            latency_ms=random.uniform(300, 1500),
        )
    
    print(tracker.summary())
```

### Running the Context Tracker

```bash
python context_tracker.py
```

This gives you a clear picture of how your context budget is being spent and what it costs at scale — information that's essential for making good context engineering decisions.

---

## 10. Key Takeaways

```
┌─────────────────────────────────────────────────────────────────┐
│  Key Takeaways — Chapter 01                                     │
│                                                                 │
│  1. LLMs process all context tokens in parallel (prefill),     │
│     then generate output tokens one at a time. Every input     │
│     token attends to every other — it's O(n²).                 │
│                                                                 │
│  2. Tokens ≠ words. 1 word ≈ 1.3 tokens for English prose.    │
│     Code, JSON, and URLs are token-expensive per character.    │
│                                                                 │
│  3. Position matters: models pay more attention to context     │
│     at the start and end. Critical info buried in the middle   │
│     of long contexts will be underweighted or ignored.         │
│                                                                 │
│  4. Token context windows range from 128K (GPT-4o) to 1M+     │
│     (Gemini). Bigger isn't always better — large contexts      │
│     increase cost, latency, and noise.                         │
│                                                                 │
│  5. Token economics are real. Reducing avg context by 4x on    │
│     a high-volume app can save tens of thousands of dollars    │
│     per month.                                                 │
│                                                                 │
│  6. The information density principle: maximize signal-to-     │
│     noise. Every token is real estate — fill it with signal.  │
│                                                                 │
│  7. Use tiktoken to measure before sending. Build token        │
│     budgets and track costs in development — surprises at      │
│     the billing stage are avoidable.                           │
└─────────────────────────────────────────────────────────────────┘
```

---

## What's Next

In **Chapter 02: Context Writing**, you'll learn the first core pattern in depth — how to craft system prompts that actually work, how to inject dynamic context at runtime using Jinja2 templates, how to select few-shot examples intelligently, and how to enforce structured outputs with Pydantic.

**[→ Chapter 02: Context Writing](../02-context-writing/README.md)**

---

*← [Chapter 00: Introduction](../00-introduction/README.md) | [Context Engineering Guide](../../README.md)*
