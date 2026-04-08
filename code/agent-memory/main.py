"""
AI Research Agent with Two-Tier Memory
=======================================
A ReAct (Reason + Act) agent with working memory (context window) and
long-term memory (simple in-process vector store). The agent can search,
fetch URLs, and perform calculations. Before calling external tools it first
queries long-term memory to reuse prior findings.

Requirements:
    pip install httpx numpy

Usage:
    python main.py
    # OPENAI_BASE_URL / OPENAI_API_KEY / OPENAI_MODEL are read from env.
    # Defaults to Ollama at http://localhost:11434/v1
"""

import json
import math
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Optional

import httpx
import numpy as np

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

BASE_URL = os.getenv("OPENAI_BASE_URL", "http://localhost:11434/v1")
API_KEY = os.getenv("OPENAI_API_KEY", "ollama")
MODEL = os.getenv("OPENAI_MODEL", "llama3.2")

MAX_STEPS = 10          # safety cap on ReAct loop iterations
OBS_MAX_CHARS = 1200    # truncate tool observations to this length
MEMORY_TOP_K = 3        # memories retrieved per step
SIMILARITY_THRESHOLD = 0.30   # minimum cosine similarity to surface a memory


# ---------------------------------------------------------------------------
# Tiny Vector Store (long-term memory)
# ---------------------------------------------------------------------------

@dataclass
class MemoryRecord:
    text: str
    embedding: np.ndarray
    source: str
    timestamp: float = field(default_factory=time.time)


class VectorMemory:
    """
    In-process vector store using numpy cosine similarity.

    In production, replace with a persistent store (SQLite + sqlite-vec,
    Qdrant, Chroma) — the interface is identical.
    """

    def __init__(self) -> None:
        self.records: list[MemoryRecord] = []

    def _embed(self, text: str) -> np.ndarray:
        """
        Bag-of-words embedding using character n-gram hashing.

        This requires no model download and is fast enough for demos.
        Replace with sentence-transformers for semantic accuracy.
        """
        tokens = re.findall(r"\w+", text.lower())
        vec = np.zeros(512, dtype=np.float32)
        for token in tokens:
            h = hash(token) % 512
            vec[h] += 1.0
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    def store(self, text: str, source: str = "") -> None:
        """Embed and store a text record."""
        embedding = self._embed(text)
        self.records.append(MemoryRecord(text=text, embedding=embedding, source=source))

    def retrieve(self, query: str, top_k: int = MEMORY_TOP_K) -> list[MemoryRecord]:
        """Return the top-k records most similar to the query."""
        if not self.records:
            return []
        q_emb = self._embed(query)
        scores = [
            np.dot(q_emb, r.embedding)   # embeddings are unit-normed
            for r in self.records
        ]
        ranked = sorted(zip(scores, self.records), key=lambda x: x[0], reverse=True)
        return [r for score, r in ranked if score >= SIMILARITY_THRESHOLD][:top_k]


# ---------------------------------------------------------------------------
# Tools available to the agent
# ---------------------------------------------------------------------------

def tool_calculator(expression: str) -> str:
    """
    Evaluate a safe mathematical expression.
    Supports: +, -, *, /, **, sqrt, log, sin, cos, pi, e
    """
    allowed_names = {
        "sqrt": math.sqrt, "log": math.log, "log10": math.log10,
        "sin": math.sin, "cos": math.cos, "tan": math.tan,
        "pi": math.pi, "e": math.e, "abs": abs, "round": round,
    }
    try:
        result = eval(expression, {"__builtins__": {}}, allowed_names)  # noqa: S307
        return str(result)
    except Exception as exc:
        return f"Error: {exc}"


def tool_search(query: str) -> str:
    """
    Mock web search. Returns plausible snippets for demo queries.
    Replace with a real search API call in production.
    """
    snippets = {
        "context window": (
            "A context window is the maximum amount of text a language model can "
            "process in a single inference call. GPT-4o has a 128k token context "
            "window; Claude 3.5 Sonnet supports 200k tokens."
        ),
        "rag": (
            "Retrieval-Augmented Generation (RAG) was introduced by Lewis et al. "
            "in 2020. It combines a retrieval component (typically a dense vector "
            "store) with a generative model to produce grounded answers."
        ),
        "react agent": (
            "The ReAct framework (Yao et al., 2022) interleaves reasoning traces "
            "with action calls. The agent alternates Thought → Action → Observation "
            "steps until it has enough information to produce a final answer."
        ),
        "mcp": (
            "The Model Context Protocol (MCP) is an open standard published by "
            "Anthropic in 2024 for connecting LLM applications to external data "
            "sources and tools via a unified interface."
        ),
    }
    query_lower = query.lower()
    for keyword, snippet in snippets.items():
        if keyword in query_lower:
            return snippet
    return f"No results found for '{query}'. Try a more specific query."


def tool_fetch_url(url: str) -> str:
    """
    Fetch a URL and return a truncated excerpt of its text content.
    Uses httpx; falls back gracefully on network errors.
    """
    try:
        resp = httpx.get(url, follow_redirects=True, timeout=10)
        resp.raise_for_status()
        # Strip HTML tags with a simple regex (good enough for demos)
        text = re.sub(r"<[^>]+>", " ", resp.text)
        text = re.sub(r"\s+", " ", text).strip()
        return text[:OBS_MAX_CHARS]
    except Exception as exc:
        return f"Failed to fetch {url}: {exc}"


TOOLS = {
    "calculator": tool_calculator,
    "search": tool_search,
    "fetch_url": tool_fetch_url,
}

TOOL_DESCRIPTIONS = """
Available tools (call by returning JSON in your Action):

- calculator(expression: str) → str
  Evaluate a math expression. E.g. {"tool": "calculator", "args": {"expression": "sqrt(144)"}}

- search(query: str) → str
  Search the web for information. E.g. {"tool": "search", "args": {"query": "context window size"}}

- fetch_url(url: str) → str
  Fetch and read the content of a URL.

To produce a final answer, use:
  {"tool": "FINAL", "args": {"answer": "your complete answer here"}}
"""


# ---------------------------------------------------------------------------
# ReAct Loop
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are a research assistant that uses tools to answer questions.

Follow the ReAct pattern strictly:
  Thought: <your reasoning about what to do next>
  Action: <JSON tool call, e.g. {"tool": "search", "args": {"query": "..."}}>

After you receive an Observation, continue with another Thought/Action pair, or
produce a FINAL action when you have enough information.

{tool_descriptions}
"""


@dataclass
class AgentState:
    question: str
    steps: list[dict[str, str]] = field(default_factory=list)
    memory: VectorMemory = field(default_factory=VectorMemory)


def parse_action(text: str) -> Optional[dict]:
    """Extract the first JSON object from a model response."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group())
    except json.JSONDecodeError:
        return None


def inject_memories(question: str, memory: VectorMemory) -> str:
    """
    Retrieve relevant long-term memories and format them for injection
    into the system prompt.
    """
    memories = memory.retrieve(question)
    if not memories:
        return ""
    lines = ["Relevant prior research (from memory):"]
    for rec in memories:
        lines.append(f"  • [{rec.source}] {rec.text[:200]}")
    return "\n".join(lines)


def run_agent(question: str, memory: VectorMemory, client: httpx.Client) -> str:
    """
    Execute the ReAct loop for a single question.

    Returns the agent's final answer string.
    """
    state = AgentState(question=question, memory=memory)
    conversation: list[dict[str, str]] = []

    # Inject long-term memories into the system prompt
    memory_block = inject_memories(question, memory)
    system_content = SYSTEM_PROMPT.format(tool_descriptions=TOOL_DESCRIPTIONS)
    if memory_block:
        system_content += f"\n\n{memory_block}"

    conversation.append({"role": "system", "content": system_content})
    conversation.append({"role": "user", "content": question})

    print(f"\n{'='*60}")
    print(f"Question: {question}")
    print("=" * 60)

    for step_num in range(1, MAX_STEPS + 1):
        # Call LLM for next thought + action
        try:
            resp = client.post(
                "/chat/completions",
                json={"model": MODEL, "messages": conversation, "max_tokens": 512},
                timeout=60,
            )
            resp.raise_for_status()
        except httpx.HTTPStatusError as e:
            return f"[LLM error] {e.response.status_code}: {e.response.text}"

        model_text = resp.json()["choices"][0]["message"]["content"].strip()
        print(f"\n[Step {step_num}] Model:\n{model_text}")

        # Append model response to conversation
        conversation.append({"role": "assistant", "content": model_text})

        # Parse action
        action = parse_action(model_text)
        if action is None:
            observation = "Could not parse an Action JSON from your response. Please include a valid JSON action."
            conversation.append({"role": "user", "content": f"Observation: {observation}"})
            continue

        tool_name = action.get("tool", "")
        args = action.get("args", {})

        # Check for final answer
        if tool_name == "FINAL":
            final_answer = args.get("answer", model_text)
            # Store the answer and question in long-term memory
            memory.store(f"Q: {question}\nA: {final_answer}", source="agent_session")
            return final_answer

        # Dispatch tool
        if tool_name not in TOOLS:
            observation = f"Unknown tool '{tool_name}'. Available: {list(TOOLS.keys())}"
        else:
            try:
                observation = TOOLS[tool_name](**args)
                # Store useful observations in long-term memory
                memory.store(observation[:500], source=f"{tool_name}:{list(args.values())[0][:40]}")
            except Exception as exc:
                observation = f"Tool error: {exc}"

        # Truncate long observations
        if len(observation) > OBS_MAX_CHARS:
            observation = observation[:OBS_MAX_CHARS] + "... [truncated]"

        print(f"[Observation] {observation[:200]}...")
        conversation.append({"role": "user", "content": f"Observation: {observation}"})

    return "Max steps reached without a final answer."


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

DEMO_QUESTIONS = [
    "What is a context window in language models, and how large are modern ones?",
    "What is RAG and when was it introduced?",
    "Calculate the square root of 2 to 4 decimal places.",
    # This question benefits from the memory stored during the previous session
    "Briefly summarize what you know about context engineering based on what we've discussed.",
]


def main() -> None:
    print("AI Research Agent with Two-Tier Memory")
    print("Using model:", MODEL, "at", BASE_URL)

    client = httpx.Client(
        base_url=BASE_URL,
        headers={"Authorization": f"Bearer {API_KEY}"},
    )

    # Shared long-term memory across all questions in this session
    shared_memory = VectorMemory()

    for question in DEMO_QUESTIONS:
        result = run_agent(question, shared_memory, client)
        print(f"\nFINAL ANSWER:\n{result}\n")
        print(f"Long-term memory size: {len(shared_memory.records)} records")

    print("\nSession complete.")


if __name__ == "__main__":
    main()
