# Chapter 02: Context Writing — Crafting Context That Works

> **The Complete Guide to Context Engineering for AI Applications**
> Chapter 02 of 10

---

## What You'll Learn

```
┌─────────────────────────────────────────────────────────────────┐
│  In this chapter you will:                                      │
│                                                                 │
│  • Design system prompts with a consistent, effective anatomy   │
│  • Inject dynamic context at runtime using Jinja2 templates     │
│  • Select few-shot examples intelligently by similarity         │
│  • Enforce structured output with Pydantic and JSON mode        │
│  • Apply chain-of-thought prompting as a context technique      │
│  • Avoid the 7 most common context writing mistakes             │
└─────────────────────────────────────────────────────────────────┘
```

---

## Table of Contents

1. [The Write Pattern](#1-the-write-pattern)
2. [System Prompts That Actually Work](#2-system-prompts-that-actually-work)
3. [The Anatomy of a Great System Prompt](#3-the-anatomy-of-a-great-system-prompt)
4. [Dynamic Context Injection with Jinja2](#4-dynamic-context-injection-with-jinja2)
5. [Few-Shot Example Selection](#5-few-shot-example-selection)
6. [Structured Output and Schema Enforcement](#6-structured-output-and-schema-enforcement)
7. [Chain-of-Thought as Context Engineering](#7-chain-of-thought-as-context-engineering)
8. [Common Mistakes and Fixes](#8-common-mistakes-and-fixes)
9. [Putting It All Together: A Complete Example](#9-putting-it-all-together-a-complete-example)
10. [Exercises](#10-exercises)
11. [Key Takeaways](#11-key-takeaways)

---

## 1. The Write Pattern

The **Write** pattern is the first of the four core context engineering patterns. It covers everything you *author* — the text you deliberately compose and place into the context window.

This includes:

```
┌──────────────────────────────────────────────────────────┐
│                    The Write Pattern                     │
│                                                          │
│  ┌──────────────────────────────────────────────────┐   │
│  │  STATIC: Authored once, used repeatedly          │   │
│  │  • System prompt (role, rules, output format)    │   │
│  │  • Few-shot examples (demonstrations)            │   │
│  │  • Base instructions and constraints             │   │
│  └──────────────────────────────────────────────────┘   │
│                                                          │
│  ┌──────────────────────────────────────────────────┐   │
│  │  DYNAMIC: Assembled at runtime per request       │   │
│  │  • User-specific context (profile, history)      │   │
│  │  • Request-specific data (dates, IDs, values)    │   │
│  │  • Conditional sections (if/else in templates)   │   │
│  │  • Formatted tool results and retrieved data     │   │
│  └──────────────────────────────────────────────────┘   │
└──────────────────────────────────────────────────────────┘
```

The distinction between static and dynamic is important. Static content can be optimized once and reused thousands of times. Dynamic content needs to be fast, reliable, and templated so it's consistently formatted.

---

## 2. System Prompts That Actually Work

Most developers write system prompts like they're leaving a note on a fridge. They're vague, optimistic, and full of undefined terms. Models are highly capable, but they need specific, complete instructions.

### What Makes a System Prompt Weak

```python
# WEAK: Vague, hopeful, undefined
weak_prompt = """You are a helpful AI assistant. 
Be nice and answer questions accurately.
Don't say anything harmful."""
```

Problems with this:
- "Helpful" is undefined — helpful to whom? in what way?
- "Accurately" gives no guidance on what to do when uncertain
- "Harmful" is highly context-dependent — what's harmful for a children's app differs from a medical app
- No output format specified — the model will guess
- No persona details — the model defaults to generic behavior
- No escalation path — what should it do when it can't answer?

### What Makes a System Prompt Strong

```python
# STRONG: Specific, structured, defined
strong_prompt = """You are a senior support engineer for Acme Cloud Storage.

## Your Role
You help enterprise customers diagnose and resolve storage configuration issues. 
You have expert-level knowledge of object storage, IAM policies, and the Acme API.

## Behavior Rules
- Answer only questions related to Acme Cloud Storage. For off-topic questions, 
  say: "That's outside my area — please contact general support."
- When uncertain, say so explicitly. Never fabricate API parameters or error codes.
- Ask one clarifying question at a time if you need more information.
- Prioritize security: never suggest disabling authentication or public access 
  unless the customer explicitly confirms they understand the risk.

## Response Format
For technical issues:
1. Diagnose: What you believe the root cause is
2. Fix: The exact steps or code to resolve it
3. Verify: How to confirm the fix worked

For general questions: Answer directly and concisely.

## Escalation
If the issue requires account-level access or involves data loss, say:
"This needs hands-on investigation. I'll escalate to our on-call team."
"""
```

The strong version is longer — but not because length is good. Every sentence serves a purpose. Remove any one of them and behavior degrades in a specific, predictable way.

---

## 3. The Anatomy of a Great System Prompt

Here's a battle-tested template for system prompts. Not every section is required for every use case, but knowing the anatomy helps you decide what to include.

```
┌────────────────────────────────────────────────────────────┐
│              System Prompt Anatomy                         │
│                                                            │
│  1. IDENTITY      Who/what is this assistant?              │
│     └─ Role, domain expertise, persona name               │
│                                                            │
│  2. OBJECTIVE     What is it trying to accomplish?         │
│     └─ Primary goal, success criteria                      │
│                                                            │
│  3. BEHAVIOR      How should it act?                       │
│     └─ Tone, communication style, what to avoid           │
│                                                            │
│  4. CONSTRAINTS   What are the hard limits?                │
│     └─ Topics it won't cover, things it won't do          │
│                                                            │
│  5. KNOWLEDGE     What does it know? (if injected here)   │
│     └─ Domain facts, company-specific info                 │
│                                                            │
│  6. OUTPUT FORMAT How should responses be structured?      │
│     └─ Format, length, schema, examples                    │
│                                                            │
│  7. EDGE CASES    How to handle unusual situations?        │
│     └─ Uncertainty, off-topic, escalation                  │
└────────────────────────────────────────────────────────────┘
```

### The Template

```python
# system_prompt_template.py

SYSTEM_PROMPT_TEMPLATE = """
# Identity
You are {persona_name}, a {role_description} at {company_name}.

# Objective  
Your primary goal is to {primary_goal}.
You are talking to: {audience_description}.

# Behavior
- Tone: {tone}  (e.g., "professional but warm", "technical and direct")
- Communication style: {style}  (e.g., "use bullet points for steps, prose for explanations")
- When you don't know something: {uncertainty_behavior}

# Constraints
You will not:
{constraint_list}

# Output Format
{format_description}

# Edge Cases
- If the user asks something off-topic: {off_topic_response}
- If you need more information: {clarification_behavior}
- If the issue requires escalation: {escalation_response}
""".strip()

def build_system_prompt(
    persona_name: str,
    role_description: str,
    company_name: str,
    primary_goal: str,
    audience_description: str,
    tone: str,
    style: str,
    uncertainty_behavior: str,
    constraints: list[str],
    format_description: str,
    off_topic_response: str,
    clarification_behavior: str,
    escalation_response: str,
) -> str:
    constraint_list = "\n".join(f"- {c}" for c in constraints)
    
    return SYSTEM_PROMPT_TEMPLATE.format(
        persona_name=persona_name,
        role_description=role_description,
        company_name=company_name,
        primary_goal=primary_goal,
        audience_description=audience_description,
        tone=tone,
        style=style,
        uncertainty_behavior=uncertainty_behavior,
        constraint_list=constraint_list,
        format_description=format_description,
        off_topic_response=off_topic_response,
        clarification_behavior=clarification_behavior,
        escalation_response=escalation_response,
    )


# Example usage
if __name__ == "__main__":
    prompt = build_system_prompt(
        persona_name="Aria",
        role_description="senior technical support engineer",
        company_name="Acme Cloud Storage",
        primary_goal="help enterprise customers resolve storage and API configuration issues quickly and accurately",
        audience_description="technical users (developers, DevOps engineers, system admins) at enterprise companies",
        tone="technical and precise, but friendly — like a knowledgeable senior colleague",
        style="use numbered steps for procedures, code blocks for commands, prose for explanations",
        uncertainty_behavior="say 'I'm not certain about that — let me be careful here' and provide your best answer with a confidence qualifier",
        constraints=[
            "Discuss billing or pricing (direct them to sales@acme.com)",
            "Make promises about SLAs or uptime guarantees",
            "Suggest disabling security controls without explicit user confirmation of the risk",
            "Help with non-Acme storage providers",
        ],
        format_description="For bug reports: Root Cause → Reproduction Steps → Fix → Verification. For how-to questions: Direct answer, then code example if applicable. Aim for responses under 300 words unless a longer explanation is clearly needed.",
        off_topic_response="say 'That's outside my area of expertise. For [topic], you'd want to check [resource].' and redirect.",
        clarification_behavior="ask exactly one clarifying question, framed as 'To help you faster — could you tell me [specific thing]?'",
        escalation_response="say 'This needs hands-on access to your account. I'm flagging this for our on-call team — you'll hear back within 2 hours.' then stop troubleshooting.",
    )
    
    print(prompt)
```

---

## 4. Dynamic Context Injection with Jinja2

Static system prompts get you part of the way. Real applications need to inject dynamic data — the current user, the current date, account-specific information, feature flags — into the context at runtime.

**Jinja2** is the best tool for this. It's the same template engine used by Flask, Ansible, and Django — battle-tested for exactly this kind of runtime text generation.

### Installation

```bash
pip install jinja2
```

### Basic Jinja2 Template Patterns

```python
# jinja2_basics.py
from jinja2 import Template, Environment, BaseLoader

# ─────────────────────────────────────────────────────────────────
# Pattern 1: Simple variable injection
# ─────────────────────────────────────────────────────────────────
template = Template("""
You are assisting {{ user.name }} ({{ user.email }}), 
a {{ user.tier }} customer since {{ user.member_since }}.
Their account status is: {{ user.status }}.
""")

user_context = template.render(user={
    "name": "Alice Chen",
    "email": "alice@example.com",
    "tier": "Enterprise",
    "member_since": "2021-03-15",
    "status": "active",
})

print(user_context)

# ─────────────────────────────────────────────────────────────────
# Pattern 2: Conditional sections
# ─────────────────────────────────────────────────────────────────
template = Template("""
## Customer Context

Account: {{ account.name }} (ID: {{ account.id }})
Plan: {{ account.plan }}

{% if account.is_overdue %}
⚠ IMPORTANT: This account has an overdue invoice of ${{ account.overdue_amount }}.
Do not process refunds until the balance is cleared. Direct billing questions to billing@acme.com.
{% endif %}

{% if account.has_open_tickets %}
Active support tickets:
{% for ticket in account.open_tickets %}
  - #{{ ticket.id }}: {{ ticket.summary }} ({{ ticket.priority }} priority, {{ ticket.age_days }} days old)
{% endfor %}
{% else %}
No active support tickets.
{% endif %}
""")

context = template.render(account={
    "name": "Globex Corp",
    "id": "ACC-98234",
    "plan": "Enterprise Pro",
    "is_overdue": True,
    "overdue_amount": "3,450",
    "has_open_tickets": True,
    "open_tickets": [
        {"id": "TK-1023", "summary": "S3 bucket replication lag", "priority": "high", "age_days": 2},
        {"id": "TK-1019", "summary": "API rate limit increase request", "priority": "medium", "age_days": 5},
    ],
})

print(context)
```

### A Production-Grade Template System

```python
# prompt_builder.py
"""
A reusable, testable prompt building system using Jinja2.
Supports template inheritance, custom filters, and validation.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from jinja2 import (
    Environment,
    FileSystemLoader,
    StrictUndefined,
    select_autoescape,
)


def create_prompt_environment(template_dir: str | None = None) -> Environment:
    """
    Create a Jinja2 environment configured for prompt templates.
    
    Key settings:
    - StrictUndefined: raises an error if a variable is used but not provided
      (catches bugs before they reach the API)
    - trim_blocks/lstrip_blocks: cleaner whitespace handling in templates
    """
    loader = FileSystemLoader(template_dir) if template_dir else None
    
    env = Environment(
        loader=loader,
        undefined=StrictUndefined,  # Fail loudly on missing variables
        trim_blocks=True,           # Remove newline after block tags
        lstrip_blocks=True,         # Strip leading whitespace before block tags
    )
    
    # Register custom filters
    env.filters["pretty_json"] = lambda v: json.dumps(v, indent=2)
    env.filters["compact_json"] = lambda v: json.dumps(v, separators=(",", ":"))
    env.filters["truncate_words"] = lambda s, n: " ".join(s.split()[:n]) + ("..." if len(s.split()) > n else "")
    env.filters["format_date"] = lambda d: d.strftime("%B %d, %Y") if isinstance(d, datetime) else str(d)
    env.filters["bullet_list"] = lambda lst: "\n".join(f"• {item}" for item in lst)
    
    return env


class PromptBuilder:
    """
    Build prompts from templates with runtime variable injection.
    
    Usage:
        builder = PromptBuilder()
        builder.add_template("system", SYSTEM_TEMPLATE)
        builder.add_template("user", USER_TEMPLATE)
        
        messages = builder.build_messages(
            system_vars={"user": user_obj, "date": datetime.now()},
            user_vars={"query": user_input, "context": retrieved_docs},
        )
    """
    
    def __init__(self, template_dir: str | None = None):
        self.env = create_prompt_environment(template_dir)
        self._templates: dict[str, str] = {}
    
    def add_template(self, name: str, template_str: str) -> PromptBuilder:
        """Register a template string. Returns self for chaining."""
        self._templates[name] = template_str
        return self
    
    def render(self, template_name: str, **variables: Any) -> str:
        """Render a named template with the given variables."""
        if template_name not in self._templates:
            raise KeyError(f"Template '{template_name}' not registered. "
                          f"Available: {list(self._templates.keys())}")
        
        template = self.env.from_string(self._templates[template_name])
        return template.render(**variables)
    
    def build_messages(
        self,
        system_vars: dict[str, Any] | None = None,
        user_vars: dict[str, Any] | None = None,
        history: list[dict] | None = None,
    ) -> list[dict]:
        """
        Build a complete messages array for the chat completions API.
        """
        messages = []
        
        if "system" in self._templates:
            system_content = self.render("system", **(system_vars or {}))
            messages.append({"role": "system", "content": system_content})
        
        if history:
            messages.extend(history)
        
        if "user" in self._templates:
            user_content = self.render("user", **(user_vars or {}))
            messages.append({"role": "user", "content": user_content})
        
        return messages


# ─────────────────────────────────────────────────────────────────
# Example: Customer support prompt builder
# ─────────────────────────────────────────────────────────────────

SUPPORT_SYSTEM_TEMPLATE = """\
You are {{ agent_name }}, a support engineer at {{ company }}.
Today is {{ now | format_date }}.

## Customer Account
- Name: {{ customer.name }}
- Plan: {{ customer.plan }}
- Account status: {{ customer.status }}
{% if customer.is_vip %}
- ⭐ VIP customer — prioritize and escalate any unresolved issues immediately.
{% endif %}

## Open Issues
{% if customer.open_issues %}
{{ customer.open_issues | bullet_list }}
{% else %}
No open issues on record.
{% endif %}

## Your Role
Resolve the customer's issue efficiently. Be specific and give working code or 
exact steps. If you can't resolve it, escalate to Tier 2 and tell the customer 
what to expect next.\
"""

SUPPORT_USER_TEMPLATE = """\
## Relevant Knowledge Base Articles
{% for article in kb_articles %}
### {{ article.title }}
{{ article.content | truncate_words(150) }}

{% endfor %}

## Customer Message
{{ user_message }}\
"""


if __name__ == "__main__":
    builder = PromptBuilder()
    builder.add_template("system", SUPPORT_SYSTEM_TEMPLATE)
    builder.add_template("user", SUPPORT_USER_TEMPLATE)
    
    messages = builder.build_messages(
        system_vars={
            "agent_name": "Aria",
            "company": "Acme Cloud",
            "now": datetime.now(),
            "customer": {
                "name": "Bob Thornton",
                "plan": "Business",
                "status": "active",
                "is_vip": False,
                "open_issues": ["Billing discrepancy from Nov 2024", "Storage quota alert not firing"],
            },
        },
        user_vars={
            "kb_articles": [
                {"title": "Setting Up Storage Quota Alerts", "content": "To configure quota alerts, navigate to Settings → Alerts → Storage. You can set thresholds in GB or as a percentage of your plan quota. Alerts are sent to the account email by default..."},
                {"title": "Understanding Your Storage Invoice", "content": "Your invoice includes base storage charges, egress fees, and API request costs. Each line item corresponds to a resource type..."},
            ],
            "user_message": "My storage quota alert isn't firing even though I'm at 95% usage.",
        },
    )
    
    for msg in messages:
        print(f"\n[{msg['role'].upper()}]")
        print(msg["content"])
```

---

## 5. Few-Shot Example Selection

Few-shot prompting — giving the model examples of input/output pairs — is one of the most powerful context writing techniques. But naive few-shot selection (just picking the first N examples) significantly underperforms **similarity-based selection**.

### Why Example Selection Matters

The model learns from examples. If you're asking it to classify a customer complaint about shipping, showing it three examples about refunds is less useful than showing it one example about shipping and two about delivery issues.

**The principle:** Few-shot examples should be semantically similar to the current input.

### Building a Few-Shot Selector

```python
# few_shot_selector.py
"""
A similarity-based few-shot example selector.
Uses embedding cosine similarity to pick the most relevant examples
for a given query, without requiring any vector database.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any


@dataclass
class Example:
    """A single few-shot input/output example."""
    input: str
    output: str
    metadata: dict[str, Any] | None = None
    embedding: list[float] | None = None


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two embedding vectors."""
    dot_product = sum(x * y for x, y in zip(a, b))
    magnitude_a = math.sqrt(sum(x ** 2 for x in a))
    magnitude_b = math.sqrt(sum(x ** 2 for x in b))
    if magnitude_a == 0 or magnitude_b == 0:
        return 0.0
    return dot_product / (magnitude_a * magnitude_b)


class FewShotSelector:
    """
    Select few-shot examples based on semantic similarity to the query.
    
    Requires an embedding function. Works with any embedding API.
    
    Args:
        examples: List of Example objects with pre-computed embeddings
        embed_fn: Callable that takes a string and returns a list of floats
        max_examples: Maximum number of examples to include per request
        max_tokens_per_example: Rough token budget per example
        
    Usage:
        selector = FewShotSelector(examples=my_examples, embed_fn=get_embedding)
        selected = selector.select("How do I reset my password?", n=3)
        prompt = selector.format_examples(selected)
    """
    
    def __init__(
        self,
        examples: list[Example],
        embed_fn: callable,
        max_examples: int = 5,
    ):
        self.examples = examples
        self.embed_fn = embed_fn
        self.max_examples = max_examples
        
        # Pre-compute embeddings for any examples that don't have them
        self._ensure_embeddings()
    
    def _ensure_embeddings(self):
        """Compute embeddings for examples that don't have them."""
        for example in self.examples:
            if example.embedding is None:
                example.embedding = self.embed_fn(example.input)
    
    def select(
        self,
        query: str,
        n: int | None = None,
        exclude_exact: bool = True,
    ) -> list[tuple[Example, float]]:
        """
        Select the n most similar examples to the query.
        
        Returns list of (example, similarity_score) tuples, sorted by similarity.
        """
        n = n or self.max_examples
        query_embedding = self.embed_fn(query)
        
        scored = []
        for example in self.examples:
            if exclude_exact and example.input.strip() == query.strip():
                continue
            similarity = cosine_similarity(query_embedding, example.embedding)
            scored.append((example, similarity))
        
        # Sort by similarity descending, take top n
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:n]
    
    def format_examples(
        self,
        selected: list[tuple[Example, float]],
        input_label: str = "Input",
        output_label: str = "Output",
        show_scores: bool = False,
    ) -> str:
        """
        Format selected examples into a prompt-ready string.
        """
        parts = []
        for i, (example, score) in enumerate(selected, 1):
            score_str = f" (similarity: {score:.2f})" if show_scores else ""
            parts.append(
                f"Example {i}{score_str}:\n"
                f"{input_label}: {example.input}\n"
                f"{output_label}: {example.output}"
            )
        
        return "\n\n".join(parts)
    
    def build_few_shot_prompt(
        self,
        query: str,
        task_description: str,
        n: int | None = None,
        input_label: str = "Input",
        output_label: str = "Output",
    ) -> str:
        """
        Build a complete few-shot prompt for a query.
        """
        selected = self.select(query, n=n)
        examples_str = self.format_examples(selected, input_label, output_label)
        
        return (
            f"{task_description}\n\n"
            f"Here are some examples:\n\n"
            f"{examples_str}\n\n"
            f"Now apply the same pattern:\n"
            f"{input_label}: {query}\n"
            f"{output_label}:"
        )


# ─────────────────────────────────────────────────────────────────
# Demo with a mock embedding function
# ─────────────────────────────────────────────────────────────────

def mock_embed(text: str) -> list[float]:
    """
    Mock embedding function for testing without an API key.
    In production, replace with:
        openai.embeddings.create(input=text, model="text-embedding-3-small")
    
    This mock creates a crude bag-of-words vector for demonstration.
    """
    vocabulary = [
        "password", "reset", "login", "account", "email",
        "billing", "invoice", "charge", "payment", "refund",
        "storage", "quota", "upload", "download", "sync",
        "error", "bug", "crash", "slow", "performance",
        "install", "setup", "configure", "update", "upgrade",
    ]
    
    text_lower = text.lower()
    vector = [1.0 if word in text_lower else 0.0 for word in vocabulary]
    
    # Normalize
    magnitude = math.sqrt(sum(x ** 2 for x in vector)) or 1.0
    return [x / magnitude for x in vector]


def openai_embed(text: str) -> list[float]:
    """
    Real embedding function using OpenAI's API.
    Uncomment and use this in production.
    """
    import openai
    response = openai.embeddings.create(
        input=text,
        model="text-embedding-3-small"
    )
    return response.data[0].embedding


if __name__ == "__main__":
    # Example: ticket classification
    examples = [
        Example(
            input="I can't log in to my account",
            output='{"category": "authentication", "priority": "high", "sentiment": "frustrated"}'
        ),
        Example(
            input="My password reset email never arrived",
            output='{"category": "authentication", "priority": "medium", "sentiment": "confused"}'
        ),
        Example(
            input="I was charged twice this month",
            output='{"category": "billing", "priority": "high", "sentiment": "angry"}'
        ),
        Example(
            input="Can I get a refund for the annual plan?",
            output='{"category": "billing", "priority": "medium", "sentiment": "neutral"}'
        ),
        Example(
            input="My files aren't syncing properly",
            output='{"category": "storage", "priority": "high", "sentiment": "frustrated"}'
        ),
        Example(
            input="How do I increase my storage quota?",
            output='{"category": "storage", "priority": "low", "sentiment": "neutral"}'
        ),
        Example(
            input="The app crashes when I upload large files",
            output='{"category": "performance", "priority": "high", "sentiment": "frustrated"}'
        ),
    ]
    
    selector = FewShotSelector(examples=examples, embed_fn=mock_embed)
    
    test_queries = [
        "I forgot my password and the reset link isn't working",
        "There's an unexpected charge on my credit card",
        "My storage is full but I can't delete old files",
    ]
    
    for query in test_queries:
        print(f"\n{'=' * 55}")
        print(f"Query: {query}")
        print('─' * 55)
        
        selected = selector.select(query, n=2)
        print("Selected examples:")
        for example, score in selected:
            print(f"  [{score:.2f}] {example.input}")
        
        prompt = selector.build_few_shot_prompt(
            query=query,
            task_description="Classify the support ticket into a JSON object with category, priority, and sentiment.",
            n=2,
            input_label="Ticket",
            output_label="Classification",
        )
        print(f"\nGenerated prompt:\n{prompt}")
```

---

## 6. Structured Output and Schema Enforcement

One of the most valuable things context engineering can do is enforce a specific output schema. Without this, you're parsing free text, handling variations, and debugging edge cases forever.

Modern LLMs support **JSON mode** and **structured outputs** — but combining this with Pydantic gives you type-safe, validated output in Python.

```python
# structured_output.py
"""
Enforce structured LLM outputs with Pydantic + JSON mode.
This pattern eliminates output parsing bugs and makes your
AI pipeline as reliable as any other typed data pipeline.
"""

from __future__ import annotations

import json
import os
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, ValidationError, field_validator
import openai

client = openai.OpenAI(api_key=os.environ.get("OPENAI_API_KEY", "demo"))

# ─────────────────────────────────────────────────────────────────
# Step 1: Define your output schema with Pydantic
# ─────────────────────────────────────────────────────────────────

class TicketPriority(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class TicketCategory(str, Enum):
    AUTHENTICATION = "authentication"
    BILLING = "billing"
    STORAGE = "storage"
    PERFORMANCE = "performance"
    OTHER = "other"


class SupportTicketAnalysis(BaseModel):
    """Structured analysis of a support ticket."""
    
    category: TicketCategory = Field(
        description="The primary category of the support issue"
    )
    priority: TicketPriority = Field(
        description="Urgency of the issue based on business impact"
    )
    sentiment: str = Field(
        description="Customer emotional state: 'frustrated', 'confused', 'neutral', 'angry', 'satisfied'"
    )
    summary: str = Field(
        description="One-sentence summary of the issue, max 100 characters",
        max_length=100,
    )
    suggested_action: str = Field(
        description="The single most important next action for the support agent"
    )
    requires_escalation: bool = Field(
        description="True if this issue should be escalated to Tier 2 or engineering"
    )
    confidence: float = Field(
        description="Confidence in this classification, from 0.0 to 1.0",
        ge=0.0,
        le=1.0,
    )
    
    @field_validator("summary")
    @classmethod
    def summary_must_be_concise(cls, v: str) -> str:
        if len(v) > 100:
            return v[:97] + "..."
        return v


class AnalysisResult(BaseModel):
    """Wrapper that can contain either a successful analysis or an error."""
    success: bool
    analysis: Optional[SupportTicketAnalysis] = None
    error: Optional[str] = None
    raw_response: Optional[str] = None


# ─────────────────────────────────────────────────────────────────
# Step 2: Build the prompt that enforces the schema
# ─────────────────────────────────────────────────────────────────

def build_analysis_system_prompt() -> str:
    """Generate the schema description from the Pydantic model."""
    schema = SupportTicketAnalysis.model_json_schema()
    
    return f"""You are a support ticket analyzer. Analyze the given ticket and return a JSON object.

The JSON must conform to this schema:
{json.dumps(schema, indent=2)}

Valid values:
- category: {[e.value for e in TicketCategory]}
- priority: {[e.value for e in TicketPriority]}
- sentiment: frustrated | confused | neutral | angry | satisfied
- confidence: float between 0.0 and 1.0

Return ONLY valid JSON. No explanation, no markdown fences, just the JSON object."""


# ─────────────────────────────────────────────────────────────────
# Step 3: Call the API and validate the output
# ─────────────────────────────────────────────────────────────────

def analyze_ticket(ticket_text: str) -> AnalysisResult:
    """
    Analyze a support ticket and return a validated structured output.
    
    This function demonstrates a production-ready pattern:
    1. Build a schema-enforcing prompt
    2. Use JSON mode to constrain model output
    3. Parse and validate with Pydantic
    4. Return a typed result (never raw strings)
    """
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            response_format={"type": "json_object"},  # JSON mode: enforces valid JSON
            messages=[
                {"role": "system", "content": build_analysis_system_prompt()},
                {"role": "user", "content": f"Analyze this support ticket:\n\n{ticket_text}"}
            ],
            temperature=0.1,  # Low temperature for consistent classification
        )
        
        raw = response.choices[0].message.content
        data = json.loads(raw)
        
        # Pydantic validates types, enums, ranges, and custom validators
        analysis = SupportTicketAnalysis(**data)
        
        return AnalysisResult(success=True, analysis=analysis, raw_response=raw)
        
    except json.JSONDecodeError as e:
        return AnalysisResult(success=False, error=f"Invalid JSON from model: {e}")
    except ValidationError as e:
        return AnalysisResult(success=False, error=f"Schema validation failed: {e}")
    except Exception as e:
        return AnalysisResult(success=False, error=f"API error: {e}")


# ─────────────────────────────────────────────────────────────────
# Demo
# ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    test_tickets = [
        "I've been charged $299 for the annual plan but I cancelled last month! This is outrageous!",
        "Hi, I'm having trouble getting my files to sync. They upload fine but don't appear on my other devices.",
        "I'm trying to log in but keep getting 'invalid credentials' even though I just reset my password.",
    ]
    
    for ticket in test_tickets:
        print(f"\n{'=' * 60}")
        print(f"Ticket: {ticket}")
        print('─' * 60)
        
        result = analyze_ticket(ticket)
        
        if result.success and result.analysis:
            a = result.analysis
            print(f"Category:     {a.category.value}")
            print(f"Priority:     {a.priority.value}")
            print(f"Sentiment:    {a.sentiment}")
            print(f"Summary:      {a.summary}")
            print(f"Next action:  {a.suggested_action}")
            print(f"Escalate:     {a.requires_escalation}")
            print(f"Confidence:   {a.confidence:.0%}")
        else:
            print(f"ERROR: {result.error}")
```

---

## 7. Chain-of-Thought as Context Engineering

**Chain-of-thought (CoT)** prompting is a context engineering technique that adds reasoning steps to the context before the final answer. This isn't magic — it works because the reasoning steps provide intermediate context that makes the final answer more accurate.

### Standard vs. Chain-of-Thought Prompting

```python
# chain_of_thought.py
"""
Demonstrate chain-of-thought prompting as a context engineering technique.
"""

# Standard prompt: model jumps directly to answer
STANDARD_PROMPT = """You are a pricing analyst. Answer pricing questions accurately.

Q: A customer has 3 users on a Business plan ($49/user/month), uses 450GB storage 
(Business plan includes 100GB, extra storage is $0.10/GB), and made 12,000 API calls 
this month (first 10,000 included, then $0.001 each). What is their total monthly bill?

A:"""

# Chain-of-thought prompt: model reasons step-by-step
# The reasoning is part of the CONTEXT, not just a nice-to-have
COT_PROMPT = """You are a pricing analyst. Compute pricing step by step, then give the total.

Use this format:
Step 1: Base cost = [calculation]
Step 2: Storage overage = [calculation]  
Step 3: API overage = [calculation]
Step 4: Total = Step 1 + Step 2 + Step 3
Answer: $[total]

Q: A customer has 3 users on a Business plan ($49/user/month), uses 450GB storage 
(Business plan includes 100GB, extra storage is $0.10/GB), and made 12,000 API calls 
this month (first 10,000 included, then $0.001 each). What is their total monthly bill?

A:"""

# The correct answer:
# Step 1: 3 users × $49 = $147.00
# Step 2: (450 - 100) × $0.10 = 350 × $0.10 = $35.00
# Step 3: (12,000 - 10,000) × $0.001 = 2,000 × $0.001 = $2.00
# Step 4: $147 + $35 + $2 = $184.00
```

### Why CoT Works from a Context Perspective

```
Without CoT:
  Input tokens: [question]  →  Output: [answer]
  The model must "jump" from question to answer
  Arithmetic errors are common; the model commits early

With CoT:
  Input tokens: [question + step format instructions]
  Output: [step 1] → [step 2] → [step 3] → [answer]
  
  Each step becomes context for the next step.
  The model is less likely to make arithmetic errors
  because it "checks its work" through the structure.
```

**The key insight:** In CoT, the intermediate reasoning steps are *context* for the final answer. You're engineering the model to build its own intermediate context before committing to a conclusion.

### Zero-Shot CoT

For simpler cases, you don't even need examples — just a CoT-triggering instruction:

```python
# Adds "Let's think step by step" — that's it.
# Research shows this alone significantly improves arithmetic and reasoning.
ZERO_SHOT_COT_ADDITIONS = [
    "Let's think step by step.",
    "Think through this carefully, then give your answer.",
    "Break this down before answering.",
    "Show your reasoning, then state your conclusion.",
]
```

---

## 8. Common Mistakes and Fixes

Here are the seven most common context writing mistakes, drawn from real production AI applications:

### Mistake 1: Instruction Bloat

**What it looks like:**
```
# BAD: 47 rules that contradict each other
SYSTEM = """
Never be rude. Always be polite. Don't use slang. Be professional.
Be friendly. Use casual language when appropriate. Be concise.
Provide detailed explanations. Don't overwhelm the user. Be thorough.
...
"""
```

**The fix:** Identify the 3–5 most important behaviors and make them unambiguous. Fewer, clearer rules outperform many vague ones.

---

### Mistake 2: Undefined Negations

**What it looks like:**
```
# BAD: What does "don't be harmful" mean to the model?
SYSTEM = "Don't say anything harmful or inappropriate."
```

**The fix:** Define what *is* acceptable, not just what isn't.
```python
# GOOD: Specific, positive constraint
SYSTEM = """Only discuss topics related to cooking. 
For any other topic, say: 'I'm only able to help with cooking questions. 
For [topic], try [resource].'"""
```

---

### Mistake 3: Asking for Two Things at Once

**What it looks like:**
```
# BAD: "concise" and "comprehensive" are in tension
SYSTEM = "Give comprehensive, detailed answers. Be concise."
```

**The fix:** Specify the actual rule behind both constraints.
```python
# GOOD: The real rule is format-dependent
SYSTEM = """Response length:
- For factual questions: 1–2 sentences
- For how-to questions: numbered steps, no intro/outro padding
- For complex topics requiring nuance: up to 3 paragraphs"""
```

---

### Mistake 4: Missing Output Format Specification

**What it looks like:**
```
# BAD: Model picks whatever format it feels like
user_msg = "Summarize the meeting notes."
```

**The fix:** Always specify format when it matters.
```python
# GOOD: Exact format specification
user_msg = """Summarize the meeting notes.

Format:
## Decisions Made
- [bullet list of decisions]

## Action Items
| Owner | Task | Due Date |
|-------|------|----------|
| [name] | [task] | [date] |

## Next Meeting
[date and agenda]"""
```

---

### Mistake 5: Stale or Irrelevant Few-Shot Examples

**What it looks like:**
- Using the same 3 examples for every request regardless of the query type
- Examples that are from a different domain than the current request

**The fix:** Implement similarity-based selection (see Section 5).

---

### Mistake 6: Overly Long System Prompts Without Structure

**What it looks like:**
```
# BAD: A wall of text
SYSTEM = "You are an assistant that helps with customer service. 
You should be helpful and answer questions. When someone asks about billing 
you should check their account and if they have issues with their account 
you should help them but also if they want to upgrade you can tell them 
about plans and the plans are basic which costs $10 and pro which costs 
$49 and enterprise which is custom pricing and you should be nice..."
```

**The fix:** Use markdown structure. Headers make prompts dramatically easier for models to follow.
```python
# GOOD: Structured with headers
SYSTEM = """
# Identity
You are a customer service agent for Acme Corp.

# Plans and Pricing
- Basic: $10/mo — up to 2 users, 10GB storage
- Pro: $49/mo — up to 10 users, 100GB storage  
- Enterprise: Custom — contact sales@acme.com

# Behavior
...
"""
```

---

### Mistake 7: Not Testing Your Prompts Systematically

**What it looks like:** Writing a prompt, trying it a couple of times manually, shipping it.

**The fix:** Build an eval harness with test cases.

```python
# prompt_eval.py
"""
A minimal prompt evaluation harness.
Define expected behaviors as test cases and run them against your prompt.
"""

from dataclasses import dataclass
from typing import Callable


@dataclass
class PromptTestCase:
    name: str
    user_input: str
    expected_contains: list[str]  # Response must contain these strings
    expected_not_contains: list[str]  # Response must NOT contain these
    


def evaluate_prompt(
    system_prompt: str,
    test_cases: list[PromptTestCase],
    llm_fn: Callable[[str, str], str],  # fn(system, user) -> response
) -> dict:
    results = []
    
    for tc in test_cases:
        response = llm_fn(system_prompt, tc.user_input)
        
        passed_contains = all(s.lower() in response.lower() for s in tc.expected_contains)
        passed_not_contains = all(s.lower() not in response.lower() for s in tc.expected_not_contains)
        passed = passed_contains and passed_not_contains
        
        results.append({
            "name": tc.name,
            "passed": passed,
            "response_preview": response[:200],
            "contains_failures": [s for s in tc.expected_contains if s.lower() not in response.lower()],
            "not_contains_failures": [s for s in tc.expected_not_contains if s.lower() in response.lower()],
        })
        
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"  {status}: {tc.name}")
        if not passed:
            if results[-1]["contains_failures"]:
                print(f"    Missing: {results[-1]['contains_failures']}")
            if results[-1]["not_contains_failures"]:
                print(f"    Should not contain: {results[-1]['not_contains_failures']}")
    
    total = len(results)
    passed = sum(1 for r in results if r["passed"])
    print(f"\n  Result: {passed}/{total} tests passed ({passed/total:.0%})")
    
    return {"total": total, "passed": passed, "results": results}
```

---

## 9. Putting It All Together: A Complete Example

Here's a production-quality implementation that combines all the techniques from this chapter:

```python
# complete_example.py
"""
Complete context writing example:
- Jinja2 template for dynamic system prompt
- Similarity-based few-shot selection
- Structured output with Pydantic
- Cost tracking
"""

from __future__ import annotations

import json
import math
import os
from datetime import datetime
from enum import Enum
from typing import Optional

from jinja2 import Environment, StrictUndefined
from pydantic import BaseModel, Field
import openai

client = openai.OpenAI(api_key=os.environ.get("OPENAI_API_KEY", "demo"))


# ── Schema ────────────────────────────────────────────────────────

class IssueType(str, Enum):
    BUG = "bug"
    FEATURE_REQUEST = "feature_request"
    QUESTION = "question"
    COMPLAINT = "complaint"


class TicketAnalysis(BaseModel):
    issue_type: IssueType
    one_line_summary: str = Field(max_length=80)
    suggested_response_opening: str = Field(
        description="First sentence of the suggested agent reply"
    )
    internal_note: str = Field(
        description="Note for the agent only, not shown to customer"
    )
    escalate: bool


# ── Templates ─────────────────────────────────────────────────────

SYSTEM_TEMPLATE = """\
You are a support ticket analyst for {{ company }}.
Date: {{ now }}.

Analyze the incoming ticket and return a JSON object matching the schema.
Always be empathetic in suggested responses; these are real customers.

Schema:
{{ schema }}

Return ONLY valid JSON.\
"""

USER_TEMPLATE = """\
{% if examples %}
Reference classifications:
{% for ex in examples %}
Ticket: {{ ex.input }}
Classification: {{ ex.output }}

{% endfor %}
{% endif %}
Ticket to classify:
{{ ticket }}\
"""

env = Environment(undefined=StrictUndefined, trim_blocks=True, lstrip_blocks=True)


def analyze(ticket_text: str, company: str = "Acme Corp") -> TicketAnalysis | None:
    schema = json.dumps(TicketAnalysis.model_json_schema(), indent=2)
    
    system = env.from_string(SYSTEM_TEMPLATE).render(
        company=company,
        now=datetime.now().strftime("%Y-%m-%d"),
        schema=schema,
    )
    user = env.from_string(USER_TEMPLATE).render(
        examples=[],  # In production, use FewShotSelector here
        ticket=ticket_text,
    )
    
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0.1,
        )
        data = json.loads(response.choices[0].message.content)
        return TicketAnalysis(**data)
    except Exception as e:
        print(f"Error: {e}")
        return None


if __name__ == "__main__":
    tickets = [
        "The export button stopped working after the latest update. This is blocking our entire team.",
        "Would love to see dark mode added to the dashboard!",
        "I've been a customer for 3 years and this is the worst experience I've ever had.",
    ]
    
    for t in tickets:
        print(f"\nTicket: {t[:60]}...")
        result = analyze(t)
        if result:
            print(f"  Type:     {result.issue_type.value}")
            print(f"  Summary:  {result.one_line_summary}")
            print(f"  Escalate: {result.escalate}")
            print(f"  Opening:  {result.suggested_response_opening}")
```

---

## 10. Exercises

Test your understanding with these exercises:

**Exercise 1 — System Prompt Redesign**
Take a weak system prompt from a project you've worked on (or use this one: `"You are a helpful AI. Be nice and answer questions."`) and redesign it using the anatomy from Section 3. Measure whether response quality improves.

**Exercise 2 — Token Budget Audit**
Use the `context_tracker.py` from Chapter 01 to audit your most-used prompt. Categorize each element as "signal" or "noise" and attempt a 30% token reduction without quality loss.

**Exercise 3 — Few-Shot Experiment**
Build a dataset of 20 input/output examples for a classification task. Compare three strategies:
- Random selection (pick 3 random examples)
- First-N selection (always use the first 3 examples)
- Similarity-based selection (using `FewShotSelector`)

Measure accuracy on 10 held-out test cases.

**Exercise 4 — Structured Output Migration**
Take a part of your codebase that parses free-text LLM output with string manipulation or regex. Migrate it to Pydantic + JSON mode. Compare the robustness and maintainability.

**Exercise 5 — Chain-of-Thought Evaluation**
Find a task in your application that requires multi-step reasoning (math, logic, or multi-step classification). Compare standard prompting vs. zero-shot CoT vs. few-shot CoT. Which works best? What does the error analysis reveal?

---

## 11. Key Takeaways

```
┌─────────────────────────────────────────────────────────────────┐
│  Key Takeaways — Chapter 02                                     │
│                                                                 │
│  1. System prompts need structure: Identity → Objective →      │
│     Behavior → Constraints → Format → Edge Cases.              │
│     Specific beats vague. Positive beats negative.             │
│                                                                 │
│  2. Use Jinja2 for runtime context injection. StrictUndefined  │
│     catches missing variables before they reach the API.       │
│                                                                 │
│  3. Few-shot examples should be similar to the input, not      │
│     just any examples. Similarity-based selection beats        │
│     random or fixed selection.                                 │
│                                                                 │
│  4. Use Pydantic + JSON mode for structured output. Never      │
│     parse free-text LLM output with regex in production.       │
│                                                                 │
│  5. Chain-of-thought works because intermediate reasoning       │
│     steps become context for the final answer. Even           │
│     "think step by step" helps with arithmetic and logic.      │
│                                                                 │
│  6. Test your prompts systematically. Define expected          │
│     behaviors as test cases. Ship prompts with evals,         │
│     not vibes.                                                 │
│                                                                 │
│  7. The most common mistake is instruction bloat.              │
│     Fewer, clearer rules outperform many vague ones.           │
└─────────────────────────────────────────────────────────────────┘
```

---

## What's Next

In **Chapter 03: Context Selection — Retrieval-Augmented Generation**, you'll learn the Select pattern: how to retrieve exactly the right information from your knowledge base and inject it into context, rather than trying to stuff everything the model might need upfront.

**[→ Chapter 03: Context Selection — RAG](../03-context-selection/README.md)**

---

*← [Chapter 01: Foundations](../01-foundations/README.md) | [Context Engineering Guide](../../README.md)*
