# Chapter 00: Introduction to Context Engineering

> **The Complete Guide to Context Engineering for AI Applications**
> Chapter 00 of 10

---

## What You'll Learn

```
┌─────────────────────────────────────────────────────────────────┐
│  In this chapter you will:                                      │
│                                                                 │
│  • Understand what context engineering is (and isn't)           │
│  • See why it matters more than "prompt engineering"            │
│  • Build the right mental model: LLM context = RAM              │
│  • Get a map of the 4 core patterns: Write, Select,             │
│    Compress, Isolate                                            │
│  • Run your first context engineering experiment in Python      │
└─────────────────────────────────────────────────────────────────┘
```

---

## Table of Contents

1. [What Is Context Engineering?](#1-what-is-context-engineering)
2. [Why Context Engineering, Not Just Prompt Engineering?](#2-why-context-engineering-not-just-prompt-engineering)
3. [The Mental Model: Your LLM Is a CPU, Context Is RAM](#3-the-mental-model-your-llm-is-a-cpu-context-is-ram)
4. [The 4 Core Patterns](#4-the-4-core-patterns)
5. [Before and After: A Real Example](#5-before-and-after-a-real-example)
6. [Prerequisites](#6-prerequisites)
7. [Your First Context Engineering Experiment](#7-your-first-context-engineering-experiment)
8. [Key Takeaways](#8-key-takeaways)

---

## 1. What Is Context Engineering?

**Context engineering** is the discipline of designing, building, and managing the information supplied to a large language model (LLM) at inference time — so that the model produces the most useful, accurate, and reliable response possible.

Let's break that down:

- **Designing** — making deliberate choices about what information belongs in a prompt and what doesn't.
- **Building** — writing the code, templates, and pipelines that assemble context dynamically at runtime.
- **Managing** — handling token budgets, freshness, ordering, and compression across the full lifecycle of an AI feature.

The *context* is everything the model can see when it generates a response: the system prompt, conversation history, retrieved documents, tool results, user instructions, and any examples you provide. The model has no memory beyond this window. It cannot look things up on its own (unless you give it tools). It cannot recall a conversation from yesterday. **Everything it knows, at the moment of inference, comes from what you put in the context.**

That makes context engineering the most important technical skill in applied AI development.

> **A working definition:**
>
> *Context engineering is the art and science of deciding what information goes into an LLM's context window, in what form, in what order, and at what granularity — in order to maximize the quality of the model's output while staying within token, latency, and cost constraints.*

---

## 2. Why Context Engineering, Not Just Prompt Engineering?

You've probably heard of **prompt engineering** — the practice of carefully wording your instructions to get better responses from an LLM. Prompt engineering is real and useful. But it's a narrow subset of context engineering.

Here's the hierarchy:

```
┌─────────────────────────────────────────────────────────┐
│                   Context Engineering                   │
│                                                         │
│   ┌─────────────────────────────────────────────────┐  │
│   │              Prompt Engineering                 │  │
│   │  (wording, instructions, role definitions)      │  │
│   └─────────────────────────────────────────────────┘  │
│                                                         │
│   + Retrieval-Augmented Generation (RAG)                │
│   + Memory management & conversation history            │
│   + Tool result formatting & injection                  │
│   + Few-shot example selection                          │
│   + Context compression & summarization                 │
│   + Multi-agent context isolation                       │
│   + Token budget management                             │
│   + Dynamic context assembly at runtime                 │
└─────────────────────────────────────────────────────────┘
```

Prompt engineering asks: *"How do I word this instruction better?"*

Context engineering asks: *"What is the complete information environment I'm creating for this model, and how do I engineer it systematically?"*

### Why This Distinction Matters

Consider a customer support AI. Prompt engineering might get you from "unhelpful" to "somewhat helpful." But the real gains come from:

- Injecting the **customer's account history** so the model knows who it's talking to
- Retrieving the **relevant help articles** for the specific issue
- Including the **last 5 conversation turns** as history (but not 50 — that's noise)
- Formatting **tool results** (order status, refund eligibility) in a way the model can parse
- Compressing **old conversation** into a summary when history gets long

None of that is prompt engineering. All of it is context engineering.

---

## 3. The Mental Model: Your LLM Is a CPU, Context Is RAM

Here's the mental model that will stick with you:

```
┌──────────────────────────────────────────────────────────────────┐
│                    Traditional Computer                          │
│                                                                  │
│  ┌──────────┐     ┌─────────────────┐     ┌─────────────────┐   │
│  │   CPU    │────▶│   RAM (active   │────▶│   Storage       │   │
│  │ processes│     │   working data) │     │ (long-term data)│   │
│  └──────────┘     └─────────────────┘     └─────────────────┘   │
│                                                                  │
│  OS decides what to load into RAM from storage for each task.    │
└──────────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────────────┐
│                      LLM Application                             │
│                                                                  │
│  ┌──────────┐     ┌─────────────────┐     ┌─────────────────┐   │
│  │   LLM    │────▶│  Context Window │────▶│  Your Data      │   │
│  │ processes│     │ (active tokens) │     │ (DBs, files,    │   │
│  └──────────┘     └─────────────────┘     │  APIs, memory)  │   │
│                                           └─────────────────┘   │
│  YOU are the OS. You decide what loads into the context window.  │
└──────────────────────────────────────────────────────────────────┘
```

The analogy is precise:

| Computer Concept | LLM Equivalent |
|-----------------|----------------|
| CPU | The LLM model itself |
| RAM | The context window |
| RAM size | Token limit (128K, 200K, 1M tokens) |
| What's loaded into RAM | Your system prompt, retrieved docs, history, tool results |
| Operating system | Your context engineering code |
| Thrashing (RAM overload) | Lost-in-the-middle, hallucination from noise |
| Cache | Prompt caching / KV cache |
| Virtual memory | Summarization / compression |

Just like an operating system makes smart decisions about what to load into RAM — paging in only what's needed, evicting stale data, prioritizing active processes — **your context engineering code makes smart decisions about what information the LLM gets to see.**

A poor OS wastes RAM on irrelevant data and causes thrashing. A poor context engineering strategy wastes tokens on irrelevant text and causes the model to lose focus, hallucinate, or ignore critical instructions.

---

## 4. The 4 Core Patterns

The rest of this guide is organized around four fundamental patterns. Think of them as the four operations your "operating system" can perform on context:

### Pattern 1: Write ✍️

**Crafting the information that goes into context.**

This covers everything you *author*: system prompts, instructions, few-shot examples, output format specifications, persona definitions. The goal is to write context that is clear, specific, and densely informative.

- System prompt design and structure
- Few-shot example selection and formatting
- Chain-of-thought instruction
- Template engines (Jinja2) for dynamic context assembly

*Covered in Chapter 02.*

---

### Pattern 2: Select 🔍

**Retrieving the right external information at runtime.**

The model doesn't know your company's docs, your user's account data, or what happened in the news today. Selection patterns bring in the right information from external sources — without flooding the context with everything you have.

- Retrieval-Augmented Generation (RAG)
- Semantic search and re-ranking
- Structured data retrieval
- Tool results and API responses

*Covered in Chapters 03–04.*

---

### Pattern 3: Compress 🗜️

**Fitting more signal into limited tokens.**

Token limits are real constraints. Compression patterns let you include the essence of large bodies of information without exceeding limits or drowning the model in noise.

- Conversation summarization
- Document chunking strategies
- Prompt distillation
- Context pruning

*Covered in Chapters 05–06.*

---

### Pattern 4: Isolate 🔒

**Separating concerns across agents and contexts.**

As AI systems grow more complex — with multiple agents, specialized sub-tasks, and parallel workstreams — isolation becomes critical. Each agent or sub-task should have a clean context focused on its specific job.

- Multi-agent context design
- Context namespacing
- Sub-agent orchestration
- Preventing cross-contamination

*Covered in Chapters 07–08.*

---

Here's how the four patterns fit together in a real system:

```
User Query
    │
    ▼
┌───────────────────────────────────────────────────────────┐
│                  Context Assembly Pipeline                │
│                                                           │
│  ┌─────────┐   ┌─────────┐   ┌──────────┐   ┌────────┐  │
│  │  WRITE  │   │  SELECT │   │ COMPRESS │   │ISOLATE │  │
│  │         │   │         │   │          │   │        │  │
│  │ System  │   │ Retrieve│   │Summarize │   │ Route  │  │
│  │ prompt  │   │ docs,   │   │ history, │   │ to the │  │
│  │ + few-  │   │ data,   │   │ prune    │   │ right  │  │
│  │ shots   │   │ tools   │   │ noise    │   │ agent  │  │
│  └────┬────┘   └────┬────┘   └────┬─────┘   └───┬────┘  │
│       └─────────────┴─────────────┴─────────────┘        │
│                           │                              │
│                           ▼                              │
│              ┌─────────────────────┐                     │
│              │  Assembled Context  │                     │
│              │  (≤ token budget)   │                     │
│              └─────────────────────┘                     │
└───────────────────────────────────────────────────────────┘
    │
    ▼
  LLM → Response
```

---

## 5. Before and After: A Real Example

Let's make this concrete. Suppose you're building a coding assistant. Here's what separates a mediocre implementation from a great one.

### The Naive Approach

```python
# naive_assistant.py
import openai

def answer_coding_question(user_question: str) -> str:
    response = openai.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "user", "content": user_question}
        ]
    )
    return response.choices[0].message.content

# Usage
answer = answer_coding_question(
    "Why is my function slow?"
)
print(answer)
```

**What the model sees:** A vague question with no code, no context about the codebase, no information about the performance requirements, no indication of the language or framework.

**What the model produces:** A generic list of reasons why functions can be slow in general. Useless.

---

### The Context-Engineered Approach

```python
# engineered_assistant.py
import openai

def answer_coding_question(
    user_question: str,
    code_snippet: str,
    language: str,
    recent_profiler_output: str,
    relevant_docs: list[str],
) -> str:
    
    # WRITE: A focused system prompt
    system_prompt = f"""You are a senior {language} performance engineer.
Your job is to diagnose and fix performance issues in production code.

When analyzing code:
1. Identify the specific bottleneck (don't list generalities)
2. Explain WHY it's slow at a mechanical level
3. Provide a concrete, tested fix with the corrected code
4. Estimate the expected speedup

Be direct. Skip preamble. The developer is experienced."""

    # SELECT: Inject only the relevant retrieved documentation
    doc_context = "\n\n".join([
        f"Relevant documentation:\n{doc}" 
        for doc in relevant_docs[:2]  # Top 2 most relevant
    ])

    # WRITE: Structure the user's context clearly
    user_context = f"""## Code Under Investigation

```{language}
{code_snippet}
```

## Profiler Output
```
{recent_profiler_output}
```

## Reference Documentation
{doc_context}

## Question
{user_question}"""

    response = openai.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_context}
        ]
    )
    return response.choices[0].message.content
```

**What the model sees:** A specific role, clear instructions, the actual code, profiler data, and targeted documentation. Everything it needs. Nothing it doesn't.

**What the model produces:** A precise diagnosis pointing to the specific line causing the bottleneck, a mechanical explanation, and a corrected implementation with expected performance gains.

The model didn't get smarter. The context got better.

---

### The Difference, Quantified

| Dimension | Naive | Engineered |
|-----------|-------|------------|
| Model answer relevance | Generic | Specific to the actual bug |
| Requires follow-up questions | Almost always | Rarely |
| Developer time to useful answer | 5–10 min | <1 min |
| Model "hallucination" rate | High | Low |
| Tokens used per answer | ~200 | ~1,500 |
| Value per token | Very low | Very high |

The engineered version uses more tokens but delivers exponentially more value per query.

---

## 6. Prerequisites

This guide assumes you're comfortable with:

**Python (intermediate level)**
- Functions, classes, list comprehensions
- Working with dicts and JSON
- Using pip and virtual environments
- Basic async/await (helpful for later chapters)

**LLM API basics**
- You've called the OpenAI or Anthropic API at least once
- You understand what system prompts and user messages are
- You know roughly what "tokens" are (if not, Chapter 01 covers this)

**Helpful but not required**
- Basic understanding of embeddings / vector search
- Familiarity with Pydantic for data validation
- Some exposure to Jinja2 templating

### Setting Up Your Environment

```bash
# Create a virtual environment
python -m venv context-engineering-env
source context-engineering-env/bin/activate  # Windows: .\context-engineering-env\Scripts\activate

# Install core dependencies used throughout this guide
pip install openai anthropic tiktoken pydantic jinja2 numpy
```

```python
# verify_setup.py
import openai
import tiktoken
import pydantic
import jinja2
import numpy

print("openai:", openai.__version__)
print("tiktoken:", tiktoken.__version__)
print("pydantic:", pydantic.__version__)
print("jinja2:", jinja2.__version__)
print("numpy:", numpy.__version__)
print("\nAll dependencies installed correctly!")
```

---

## 7. Your First Context Engineering Experiment

Let's run a real experiment that demonstrates the impact of context quality. This code works with any OpenAI-compatible API.

```python
# experiment_00.py
"""
Context Engineering Experiment #1:
Demonstrate how context quality affects model output quality.

This experiment sends the same question to the same model twice:
once with minimal context, once with well-engineered context.
Compare the outputs yourself.
"""

import os
from openai import OpenAI

client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

# ─────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────
MODEL = "gpt-4o-mini"  # Use mini to keep experiment cost low

# ─────────────────────────────────────────────────────────────────
# Scenario: User is debugging a slow database query
# ─────────────────────────────────────────────────────────────────

USER_QUESTION = "Why is this slow and how do I fix it?"

SLOW_QUERY = """
SELECT u.name, u.email, COUNT(o.id) as order_count, SUM(o.total) as total_spent
FROM users u
LEFT JOIN orders o ON u.id = o.user_id
LEFT JOIN order_items oi ON o.id = oi.order_id
LEFT JOIN products p ON oi.product_id = p.id
WHERE p.category = 'electronics'
GROUP BY u.id, u.name, u.email
ORDER BY total_spent DESC;
"""

SCHEMA_INFO = """
Tables:
- users: 2.3M rows, indexed on id, email
- orders: 18M rows, indexed on id, user_id, created_at  
- order_items: 54M rows, indexed on id, order_id
- products: 45K rows, indexed on id, category

Query runtime: 47 seconds
EXPLAIN shows: full table scan on order_items, nested loop join
"""


def naive_query(question: str, sql: str) -> str:
    """Minimal context — just the question and SQL."""
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "user",
                "content": f"{question}\n\n```sql\n{sql}\n```"
            }
        ],
        max_tokens=400,
    )
    return response.choices[0].message.content


def engineered_query(question: str, sql: str, schema: str) -> str:
    """Well-engineered context — role, structure, schema, execution info."""
    
    system_prompt = """You are a database performance engineer specializing in PostgreSQL query optimization.

When diagnosing slow queries:
1. Identify the specific execution plan problem first
2. Explain the complexity (e.g., O(n*m) join) in plain terms
3. Provide the exact rewritten query
4. Explain why the rewrite is faster
5. Mention any index changes needed

Be specific. Reference the actual table names and row counts provided."""

    user_message = f"""## Slow Query

```sql
{sql}
```

## Database Schema and Runtime Context
{schema}

## Question
{question}"""

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message}
        ],
        max_tokens=600,
    )
    return response.choices[0].message.content


def measure_response(label: str, fn, *args) -> dict:
    """Run a query function and collect metrics."""
    import time
    
    start = time.perf_counter()
    response = fn(*args)
    elapsed = time.perf_counter() - start
    
    word_count = len(response.split())
    
    return {
        "label": label,
        "response": response,
        "word_count": word_count,
        "latency_s": round(elapsed, 2),
    }


def main():
    print("=" * 60)
    print("Context Engineering Experiment #1")
    print("Same question. Same model. Different context.")
    print("=" * 60)

    # Run both versions
    naive_result = measure_response(
        "NAIVE", 
        naive_query, 
        USER_QUESTION, 
        SLOW_QUERY
    )
    
    engineered_result = measure_response(
        "ENGINEERED", 
        engineered_query, 
        USER_QUESTION, 
        SLOW_QUERY, 
        SCHEMA_INFO
    )

    # Display results
    for result in [naive_result, engineered_result]:
        print(f"\n{'─' * 60}")
        print(f"[{result['label']}] ({result['word_count']} words, {result['latency_s']}s)")
        print('─' * 60)
        print(result["response"])

    # Summary
    print(f"\n{'=' * 60}")
    print("SUMMARY")
    print('=' * 60)
    print(f"Naive response:      {naive_result['word_count']} words")
    print(f"Engineered response: {engineered_result['word_count']} words")
    print()
    print("Questions to ask yourself as you compare the outputs:")
    print("  1. Which response mentions specific table row counts?")
    print("  2. Which one tells you exactly what index to add?")
    print("  3. Which one gives you copy-pasteable SQL?")
    print("  4. Which one would you actually use in production?")


if __name__ == "__main__":
    main()
```

### Running the Experiment

```bash
export OPENAI_API_KEY="your-key-here"
python experiment_00.py
```

### What to Look For

When you run this, compare the two outputs on these dimensions:

| Question | Naive | Engineered |
|----------|-------|------------|
| Does it reference the actual row counts? | No | Yes |
| Does it give a specific fix or general advice? | General | Specific |
| Could you copy-paste the suggested query? | Rarely | Usually |
| Does it mention the right index to add? | Unlikely | Yes |
| Would a senior engineer consider it useful? | No | Yes |

The model hasn't changed. Its knowledge hasn't changed. Only the information environment you created for it has changed.

---

## 8. Key Takeaways

```
┌─────────────────────────────────────────────────────────────────┐
│  Key Takeaways — Chapter 00                                     │
│                                                                 │
│  1. Context engineering = designing the complete information    │
│     environment for an LLM at inference time.                  │
│                                                                 │
│  2. Prompt engineering is a subset. Context engineering is      │
│     the full discipline.                                        │
│                                                                 │
│  3. Mental model: LLM = CPU, context window = RAM.             │
│     You are the operating system.                              │
│                                                                 │
│  4. The 4 core patterns:                                        │
│     • Write   — craft instructions and examples                 │
│     • Select  — retrieve the right external information         │
│     • Compress — fit more signal into limited tokens           │
│     • Isolate — separate concerns across agents                │
│                                                                 │
│  5. The model doesn't get smarter. The context gets better.    │
│     Better context → dramatically better outputs.              │
│                                                                 │
│  6. Context quality matters more than context quantity.         │
│     Signal-to-noise ratio is everything.                       │
└─────────────────────────────────────────────────────────────────┘
```

---

## What's Next

In **Chapter 01: Foundations**, you'll learn the mechanics of how LLMs actually process context — tokens, attention, positional encoding — and why those mechanics determine the strategies we use. You'll also run hands-on experiments with the `tiktoken` library and build a token cost estimator.

**[→ Chapter 01: Foundations](../01-foundations/README.md)**

---

*Part of the [Context Engineering Guide](../../README.md) — a practical, code-first guide to building better AI applications.*
