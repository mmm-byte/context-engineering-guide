# Chapter 06: AI Agents and Context

> **What You'll Learn**
>
> - What makes an AI agent fundamentally different from a chatbot — and why context is the key distinction
> - The ReAct pattern (Reason + Act) explained through a context engineering lens
> - All four types of agent memory: working, short-term, long-term, and episodic
> - How tool use is really context engineering in disguise
> - Multi-agent orchestration: supervisor, peer-to-peer, and pipeline patterns
> - How to build a ReAct agent from scratch in pure Python (no frameworks required)
> - How to add memory (short-term and long-term) to make your agent stateful
> - How to build a three-agent research system: searcher, analyst, writer
> - The context engineering decisions that separate reliable agents from brittle ones
> - How to debug agent context failures systematically

---

## What Makes an Agent Different

Ask most people to define an "AI agent" and you'll get a vague wave at something more capable than ChatGPT. Let's be precise.

**A chatbot** receives input → produces output. One step. No persistence. No ability to take action.

**An AI agent** is characterized by a loop:

```
┌─────────────────────────────────────────────────┐
│                  THE AGENT LOOP                  │
│                                                  │
│   Observe ──► Think ──► Act ──► Observe ──► ...  │
│      │                    │         │            │
│   (update              (call      (new info      │
│    context)             tool)      enters        │
│                                   context)       │
└─────────────────────────────────────────────────┘
```

The loop is what makes it an agent. But here's what most tutorials skip: **the agent loop is fundamentally a context management loop**. At every iteration:

1. **Observe** — new information enters the context (tool results, environment state, user messages)
2. **Think** — the model reasons over the current context to decide what to do next
3. **Act** — the chosen action (tool call, response, subagent dispatch) is executed
4. **Observe** — the result of the action is added back to the context

Everything the agent "knows" at any moment is exactly what's in its context window. This means every design decision about agents is ultimately a context engineering decision:
- What goes in the context? (Memory systems)
- How much fits? (Budget management)
- How is it structured? (Prompt engineering)
- What gets removed? (Compression and forgetting)
- What gets added by tools? (Tool result design)

If you understand context engineering, you understand agent engineering.

---

## The ReAct Pattern

ReAct (Reason + Act) is the dominant architectural pattern for AI agents. It was formalized in a 2022 paper but the intuition is simple: interleave *reasoning* steps with *action* steps in the context.

Without ReAct, a model just sees: `[System][User Question][Assistant Answer]`

With ReAct, the model sees:
```
[System][User Question]
[Thought: I should search for current data first]
[Action: web_search("Q3 GDP growth rate")]
[Observation: GDP grew 2.1% in Q3...]
[Thought: Now I have the data. Let me check the forecast too.]
[Action: web_search("Q4 GDP forecast 2024")]
[Observation: Analysts expect 1.8-2.4% growth...]
[Thought: I have enough to answer well now.]
[Final Answer: Based on Q3's 2.1% growth and Q4 forecasts of 1.8-2.4%...]
```

Each `Thought/Action/Observation` cycle is an iteration of the agent loop. The growing sequence of thoughts and observations *is* the context — and managing it well is what determines whether your agent works.

### Why ReAct Helps Context Engineering

**Visibility.** Thoughts are explicit. You can read the context and understand why the agent made each decision.

**Grounding.** Observations anchor the model to real data. Without them, the model hallucinates from its training weights.

**Composability.** Each action → observation pair is a discrete, appendable unit. You can compress old cycles, keep recent ones, and manage budget granularly.

**Debuggability.** When the agent fails, you can read the thought trace and see exactly where reasoning went wrong.

---

## Agent Memory Systems

Agents need memory because they operate across time — multiple turns, multiple tool calls, multiple sessions. But memory isn't one thing. There are four distinct memory systems, each serving a different role in the agent's context.

```
┌─────────────────────────────────────────────────────────────────┐
│                    AGENT MEMORY ARCHITECTURE                     │
│                                                                  │
│  ┌─────────────────────────────────────────────────────────┐    │
│  │             WORKING MEMORY (context window)              │    │
│  │  The "desktop" — everything currently in flight         │    │
│  │  • Current task instructions                            │    │
│  │  • Recent thoughts and observations                     │    │
│  │  • Active tool results                                  │    │
│  │  Limit: model's context window (8K–200K tokens)         │    │
│  └──────────────────────────┬──────────────────────────────┘    │
│                             │  spills / retrieves               │
│             ┌───────────────┴──────────────────┐                │
│             │                                  │                │
│  ┌──────────▼──────────┐            ┌──────────▼─────────────┐  │
│  │   SHORT-TERM MEMORY  │            │   LONG-TERM MEMORY     │  │
│  │   (conversation buf) │            │   (vector store)       │  │
│  │   • Recent turns     │            │   • Past interactions  │  │
│  │   • Session history  │            │   • Learned facts      │  │
│  │   • Sliding window   │            │   • External knowledge │  │
│  │   Limit: N turns     │            │   Limit: millions of   │  │
│  └─────────────────────┘            │   chunks (by retrieval)│  │
│                                     └────────────────────────┘  │
│                                                                  │
│  ┌─────────────────────────────────────────────────────────┐    │
│  │                  EPISODIC MEMORY                         │    │
│  │  Specific past experiences: "Last Tuesday the API was   │    │
│  │  rate-limited when querying between 2-4pm"              │    │
│  │  Stored as structured events, retrieved by similarity   │    │
│  └─────────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────┘
```

### Working Memory (The Context Window)

Working memory *is* the context window. It's the agent's "desk" — fast, immediately accessible, but finite. Every token in working memory costs compute and money.

**Context engineering for working memory:**
- Keep only what's needed for the current reasoning step
- Compress completed ReAct cycles into summaries
- Use explicit structure (XML tags, headers) so the model navigates efficiently
- Budget different content types (system prompt gets X tokens, observations get Y, thoughts get Z)

### Short-Term Memory (Conversation Buffer)

Short-term memory is the recent conversation history. Unlike working memory (everything active right now), short-term memory is a sliding window of past turns — typically the last N exchanges.

```python
from collections import deque
from dataclasses import dataclass


@dataclass
class Turn:
    role: str       # "user", "assistant", "tool"
    content: str
    turn_number: int
    token_estimate: int = 0


class ShortTermMemory:
    """
    A bounded sliding window of conversation history.
    Manages token budget automatically.
    """

    def __init__(self, max_tokens: int = 4000, max_turns: int = 20):
        self.max_tokens = max_tokens
        self.max_turns = max_turns
        self.turns: deque[Turn] = deque()
        self.total_tokens = 0
        self._turn_counter = 0

    def add(self, role: str, content: str):
        token_estimate = len(content) // 4
        self._turn_counter += 1
        turn = Turn(role=role, content=content,
                    turn_number=self._turn_counter,
                    token_estimate=token_estimate)
        self.turns.append(turn)
        self.total_tokens += token_estimate
        self._enforce_budget()

    def _enforce_budget(self):
        """Drop oldest turns until we're within budget."""
        while (self.total_tokens > self.max_tokens or
               len(self.turns) > self.max_turns) and self.turns:
            evicted = self.turns.popleft()
            self.total_tokens -= evicted.token_estimate

    def to_messages(self) -> list[dict]:
        """Format as messages list for LLM API calls."""
        return [{"role": t.role, "content": t.content} for t in self.turns]

    def get_stats(self) -> dict:
        return {
            "turns": len(self.turns),
            "tokens_used": self.total_tokens,
            "token_budget": self.max_tokens,
            "oldest_turn": self.turns[0].turn_number if self.turns else None,
        }
```

### Long-Term Memory (Vector Store)

Long-term memory stores information that persists across sessions. The key mechanism is **semantic retrieval**: instead of loading all past interactions into the context (which would be millions of tokens), you embed a query and retrieve only the most relevant chunks.

```python
import hashlib
import json
from dataclasses import dataclass, field


@dataclass
class MemoryChunk:
    content: str
    metadata: dict
    chunk_id: str = field(default_factory=lambda: "")

    def __post_init__(self):
        if not self.chunk_id:
            self.chunk_id = hashlib.md5(self.content.encode()).hexdigest()[:12]


class LongTermMemory:
    """
    Long-term memory using a vector store for semantic retrieval.
    
    In production: replace FakeVectorStore with Pinecone, Weaviate,
    Chroma, pgvector, or any embedding-based store.
    """

    def __init__(self, vector_store, embedder, namespace: str = "default"):
        self.store = vector_store
        self.embedder = embedder
        self.namespace = namespace

    def remember(self, content: str, metadata: dict | None = None):
        """Store a piece of information in long-term memory."""
        chunk = MemoryChunk(content=content, metadata=metadata or {})
        embedding = self.embedder.embed(content)
        self.store.upsert(
            id=f"{self.namespace}:{chunk.chunk_id}",
            embedding=embedding,
            metadata={**chunk.metadata, "content": content, "namespace": self.namespace},
        )
        return chunk.chunk_id

    def recall(self, query: str, top_k: int = 3) -> list[dict]:
        """
        Retrieve the most relevant memories for a given query.
        Returns only top_k results — these are what enter the working context.
        """
        query_embedding = self.embedder.embed(query)
        results = self.store.query(
            embedding=query_embedding,
            top_k=top_k,
            filter={"namespace": {"$eq": self.namespace}},
        )
        return [
            {
                "content": r["metadata"]["content"],
                "relevance_score": r["score"],
                "metadata": {k: v for k, v in r["metadata"].items()
                             if k not in ("content", "namespace")},
            }
            for r in results
        ]

    def format_for_context(self, memories: list[dict]) -> str:
        """Format retrieved memories for insertion into a context."""
        if not memories:
            return ""
        lines = ["<long_term_memory>"]
        for i, mem in enumerate(memories, 1):
            score = mem["relevance_score"]
            lines.append(f"Memory {i} (relevance: {score:.2f}):")
            lines.append(mem["content"])
        lines.append("</long_term_memory>")
        return "\n".join(lines)
```

### Episodic Memory

Episodic memory stores specific events — not general knowledge, but concrete experiences like "this API failed at 3pm last Tuesday" or "user prefers bullet-point summaries over prose."

```python
from datetime import datetime


@dataclass
class Episode:
    event_type: str              # e.g., "api_failure", "user_preference", "task_completion"
    description: str
    outcome: str                 # "success", "failure", "partial"
    context_snapshot: dict       # Key state at the time
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    tags: list[str] = field(default_factory=list)


class EpisodicMemory:
    """
    Stores specific agent experiences for future reference.
    Enables the agent to learn from past failures and successes.
    """

    def __init__(self, vector_store, embedder):
        self.store = vector_store
        self.embedder = embedder
        self.episodes: list[Episode] = []  # In-memory index

    def record(self, episode: Episode):
        """Record a new experience."""
        self.episodes.append(episode)
        # Embed the description for semantic retrieval
        text = f"{episode.event_type}: {episode.description}. Outcome: {episode.outcome}"
        embedding = self.embedder.embed(text)
        self.store.upsert(
            id=episode.timestamp,
            embedding=embedding,
            metadata={
                "event_type": episode.event_type,
                "description": episode.description,
                "outcome": episode.outcome,
                "timestamp": episode.timestamp,
                "tags": json.dumps(episode.tags),
            },
        )

    def recall_similar(self, situation: str, top_k: int = 2) -> list[Episode]:
        """Recall past episodes similar to the current situation."""
        embedding = self.embedder.embed(situation)
        results = self.store.query(embedding=embedding, top_k=top_k)
        # Reconstruct Episode objects from stored metadata
        return [
            Episode(
                event_type=r["metadata"]["event_type"],
                description=r["metadata"]["description"],
                outcome=r["metadata"]["outcome"],
                context_snapshot={},
                timestamp=r["metadata"]["timestamp"],
                tags=json.loads(r["metadata"].get("tags", "[]")),
            )
            for r in results
        ]

    def format_for_context(self, episodes: list[Episode]) -> str:
        """Format past episodes as context-injection content."""
        if not episodes:
            return ""
        lines = ["<past_experiences>"]
        for ep in episodes:
            lines.append(f"[{ep.timestamp[:10]}] {ep.event_type}: {ep.description}")
            lines.append(f"  → Outcome: {ep.outcome}")
        lines.append("</past_experiences>")
        return "\n".join(lines)
```

---

## Tool Use as Context Engineering

Here's a perspective shift that unlocks better agent design: **tool use is not separate from context engineering — it is context engineering**.

When an agent calls a tool:
1. The tool call is added to the context
2. The tool executes
3. The result is added back to the context
4. The model reasons over the updated context

Every tool call is a context mutation. This means designing tools is designing context. A well-designed tool:
- Returns structured, bounded output
- Includes only what the model needs to reason next (not everything the API returns)
- Labels its output clearly so the model knows what it's reading
- Fails gracefully with informative error messages (errors are context too)

```python
from typing import Any, Callable
from functools import wraps
import json


def context_aware_tool(
    name: str,
    description: str,
    max_output_chars: int = 1500,
    output_schema: dict | None = None,
):
    """
    Decorator that turns a regular function into a context-aware tool.
    
    Wraps the output in structured XML tags, enforces output limits,
    and adds metadata so the model knows exactly what it's reading.
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs) -> str:
            try:
                raw_result = func(*args, **kwargs)

                # Serialize
                if isinstance(raw_result, (dict, list)):
                    result_str = json.dumps(raw_result, indent=2)
                else:
                    result_str = str(raw_result)

                # Enforce size limit
                if len(result_str) > max_output_chars:
                    result_str = result_str[:max_output_chars] + "\n[...truncated]"

                return (
                    f"<tool_result tool='{name}' status='success'>\n"
                    f"{result_str}\n"
                    f"</tool_result>"
                )

            except Exception as e:
                # Errors enter the context too — make them useful
                return (
                    f"<tool_result tool='{name}' status='error'>\n"
                    f"Error type: {type(e).__name__}\n"
                    f"Message: {str(e)}\n"
                    f"Suggestion: Check your input parameters and try again.\n"
                    f"</tool_result>"
                )

        wrapper.tool_metadata = {
            "name": name,
            "description": description,
            "max_output_chars": max_output_chars,
        }
        return wrapper
    return decorator


# Example tools defined with the decorator
@context_aware_tool(
    name="web_search",
    description="Search the web and return the top results with titles and snippets",
    max_output_chars=2000,
)
def web_search(query: str, num_results: int = 5) -> list[dict]:
    # In production: call a real search API
    return [
        {"title": f"Result {i} for '{query}'", "snippet": f"Snippet {i}...", "url": f"https://example.com/{i}"}
        for i in range(1, num_results + 1)
    ]


@context_aware_tool(
    name="read_file",
    description="Read the contents of a file from the local filesystem",
    max_output_chars=3000,
)
def read_file(path: str) -> str:
    with open(path, "r") as f:
        return f.read()


@context_aware_tool(
    name="python_eval",
    description="Execute a Python expression and return the result",
    max_output_chars=500,
)
def python_eval(expression: str) -> Any:
    # WARNING: Never do this in production without sandboxing
    return eval(expression, {"__builtins__": {}})
```

---

## Build a ReAct Agent from Scratch

No frameworks. No LangChain. No AutoGen. Just Python and an LLM API call. This is the clearest way to understand what's actually happening.

```python
import json
import re
from typing import Callable


class ReActAgent:
    """
    A minimal but complete ReAct agent implementation.
    
    The agent loop:
    1. Build context (system + memory + task + history)
    2. Call LLM → get Thought + Action
    3. Execute Action → get Observation
    4. Append Observation to context
    5. Repeat until "Final Answer" or max_steps reached
    """

    SYSTEM_PROMPT = """You are a helpful AI agent. You solve tasks by reasoning step-by-step
and using tools when needed.

You must follow this exact format for each step:

Thought: [your reasoning about what to do next]
Action: [tool_name]
Action Input: [the input to the tool, as JSON]

When you have enough information to answer, use:

Thought: [your final reasoning]
Final Answer: [your complete answer to the user]

Available tools:
{tool_descriptions}

Important rules:
- Always think before acting
- Use tools to gather real information, don't guess
- When a tool returns an error, try a different approach
- If you cannot complete the task, explain why in the Final Answer
"""

    def __init__(
        self,
        llm: Callable,           # Function: (messages: list[dict]) -> str
        tools: list[Callable],   # List of @context_aware_tool decorated functions
        max_steps: int = 10,
        verbose: bool = True,
    ):
        self.llm = llm
        self.tools = {t.tool_metadata["name"]: t for t in tools}
        self.max_steps = max_steps
        self.verbose = verbose

        # Build tool descriptions for the system prompt
        tool_desc_lines = []
        for name, tool in self.tools.items():
            desc = tool.tool_metadata["description"]
            tool_desc_lines.append(f"- {name}: {desc}")
        self.tool_descriptions = "\n".join(tool_desc_lines)

    def _build_system_message(self) -> dict:
        return {
            "role": "system",
            "content": self.SYSTEM_PROMPT.format(
                tool_descriptions=self.tool_descriptions
            ),
        }

    def _parse_llm_output(self, text: str) -> dict:
        """
        Parse the LLM's output to extract Thought, Action, Action Input,
        or Final Answer.
        """
        result = {"thought": None, "action": None, "action_input": None, "final_answer": None}

        # Extract Thought
        thought_match = re.search(r"Thought:\s*(.+?)(?=Action:|Final Answer:|$)", text, re.DOTALL)
        if thought_match:
            result["thought"] = thought_match.group(1).strip()

        # Extract Final Answer
        answer_match = re.search(r"Final Answer:\s*(.+?)$", text, re.DOTALL)
        if answer_match:
            result["final_answer"] = answer_match.group(1).strip()
            return result

        # Extract Action
        action_match = re.search(r"Action:\s*(.+?)(?=Action Input:|$)", text, re.DOTALL)
        if action_match:
            result["action"] = action_match.group(1).strip()

        # Extract Action Input
        input_match = re.search(r"Action Input:\s*(.+?)$", text, re.DOTALL)
        if input_match:
            raw_input = input_match.group(1).strip()
            try:
                result["action_input"] = json.loads(raw_input)
            except json.JSONDecodeError:
                # If not valid JSON, treat as a plain string
                result["action_input"] = raw_input

        return result

    def _execute_tool(self, action: str, action_input: any) -> str:
        """Execute a tool and return formatted result for context."""
        if action not in self.tools:
            return (
                f"<tool_result tool='{action}' status='error'>\n"
                f"Unknown tool: '{action}'. "
                f"Available tools: {list(self.tools.keys())}\n"
                f"</tool_result>"
            )

        tool = self.tools[action]
        if isinstance(action_input, dict):
            return tool(**action_input)
        else:
            return tool(action_input)

    def run(self, task: str) -> str:
        """
        Run the agent on a task.
        Returns the Final Answer string.
        """
        if self.verbose:
            print(f"\n{'='*60}")
            print(f"TASK: {task}")
            print('='*60)

        # Initialize the context (working memory for this run)
        context = [
            self._build_system_message(),
            {"role": "user", "content": task},
        ]

        for step in range(1, self.max_steps + 1):
            if self.verbose:
                print(f"\n--- Step {step}/{self.max_steps} ---")

            # Call the LLM with the current context
            response_text = self.llm(context)

            if self.verbose:
                print(f"LLM Output:\n{response_text}")

            # Add assistant response to context
            context.append({"role": "assistant", "content": response_text})

            # Parse the response
            parsed = self._parse_llm_output(response_text)

            # Check for final answer
            if parsed["final_answer"]:
                if self.verbose:
                    print(f"\n{'='*60}")
                    print(f"FINAL ANSWER: {parsed['final_answer']}")
                    print(f"Context length: {len(context)} messages")
                    print('='*60)
                return parsed["final_answer"]

            # Execute the requested action
            if parsed["action"]:
                observation = self._execute_tool(parsed["action"], parsed["action_input"])

                if self.verbose:
                    print(f"Observation: {observation[:200]}...")

                # Add observation to context — this is the key context mutation
                context.append({
                    "role": "user",  # Observations come in as user turns
                    "content": f"Observation: {observation}",
                })
            else:
                # No action and no final answer — nudge the model
                context.append({
                    "role": "user",
                    "content": (
                        "Observation: No action was taken. Please either use a tool "
                        "or provide a Final Answer."
                    ),
                })

        return "Max steps reached without a final answer. Please try a more specific task."


# --- Demonstration (with a mock LLM) ---

def mock_llm_step1(messages):
    """Simulates a multi-step LLM that knows what's been said."""
    history = [m["content"] for m in messages if m["role"] == "assistant"]
    if not history:
        return (
            "Thought: I need to search for current information about this topic.\n"
            "Action: web_search\n"
            'Action Input: {"query": "context engineering best practices 2024", "num_results": 3}'
        )
    elif len(history) == 1:
        return (
            "Thought: I have search results. I can now provide a comprehensive answer.\n"
            "Final Answer: Context engineering best practices include: (1) Right-sizing context "
            "windows for each task, (2) Using structured formats like XML tags for clarity, "
            "(3) Isolating contexts across agents for security, and (4) Compressing old "
            "reasoning traces to stay within token budgets."
        )
    return "Final Answer: Unable to complete task."


agent = ReActAgent(
    llm=mock_llm_step1,
    tools=[web_search],
    max_steps=5,
    verbose=True,
)

# agent.run("What are the best practices for context engineering in 2024?")
```

---

## Adding Memory to the Agent

The basic ReAct agent above is stateless — it forgets everything between runs. Let's extend it with short-term and long-term memory.

```python
class MemoryEnhancedReActAgent(ReActAgent):
    """
    ReAct agent with pluggable memory systems.
    
    Memory is injected into the context at the start of each run,
    and important outcomes are stored at the end.
    """

    def __init__(
        self,
        llm: Callable,
        tools: list[Callable],
        short_term_memory: ShortTermMemory,
        long_term_memory: LongTermMemory,
        episodic_memory: EpisodicMemory | None = None,
        max_steps: int = 10,
        verbose: bool = True,
    ):
        super().__init__(llm, tools, max_steps, verbose)
        self.stm = short_term_memory
        self.ltm = long_term_memory
        self.em = episodic_memory

    def _build_memory_context(self, task: str) -> str:
        """
        Retrieve relevant memories and format them for context injection.
        This runs before the agent loop starts.
        """
        sections = []

        # Short-term: recent conversation turns
        recent_turns = self.stm.to_messages()
        if recent_turns:
            turns_text = "\n".join(
                f"{t['role'].upper()}: {t['content'][:200]}"
                for t in recent_turns[-4:]  # Last 4 turns only
            )
            sections.append(f"<recent_conversation>\n{turns_text}\n</recent_conversation>")

        # Long-term: semantically relevant past knowledge
        memories = self.ltm.recall(task, top_k=3)
        if memories:
            sections.append(self.ltm.format_for_context(memories))

        # Episodic: similar past experiences
        if self.em:
            episodes = self.em.recall_similar(task, top_k=2)
            if episodes:
                sections.append(self.em.format_for_context(episodes))

        return "\n\n".join(sections)

    def run(self, task: str) -> str:
        """Run with memory injection and storage."""
        # Retrieve relevant memories
        memory_context = self._build_memory_context(task)

        # Build enriched task prompt
        if memory_context:
            enriched_task = f"{memory_context}\n\nCurrent Task: {task}"
        else:
            enriched_task = task

        # Run the base agent loop with enriched task
        # Override to inject memory
        context = [
            self._build_system_message(),
            {"role": "user", "content": enriched_task},
        ]

        final_answer = None
        for step in range(1, self.max_steps + 1):
            response_text = self.llm(context)
            context.append({"role": "assistant", "content": response_text})
            parsed = self._parse_llm_output(response_text)

            if parsed["final_answer"]:
                final_answer = parsed["final_answer"]
                break

            if parsed["action"]:
                observation = self._execute_tool(parsed["action"], parsed["action_input"])
                context.append({"role": "user", "content": f"Observation: {observation}"})

        if not final_answer:
            final_answer = "Max steps reached."

        # Store this interaction in memory
        self._store_to_memory(task, final_answer)
        return final_answer

    def _store_to_memory(self, task: str, result: str):
        """Save the completed task to short-term and long-term memory."""
        # Short-term: add to conversation buffer
        self.stm.add("user", task)
        self.stm.add("assistant", result)

        # Long-term: store a summary of the task and result
        summary = f"Task: {task[:200]} → Result: {result[:300]}"
        self.ltm.remember(
            content=summary,
            metadata={"type": "task_completion", "task_length": len(task)},
        )

        # Episodic: record this as an experience
        if self.em:
            from datetime import datetime
            self.em.record(Episode(
                event_type="task_completion",
                description=f"Completed: {task[:150]}",
                outcome="success",
                context_snapshot={"task": task[:100]},
            ))
```

---

## Multi-Agent Orchestration Patterns

When a single agent isn't enough, you need multi-agent systems. There are three primary orchestration patterns, each making different trade-offs in context design.

### Pattern 1: Supervisor (One Coordinates Many)

```
┌──────────────────────────────────────────┐
│            SUPERVISOR AGENT              │
│   - Sees: task + worker summaries        │
│   - Does NOT see: worker raw contexts    │
│   - Decides: which worker to use next    │
└─────────┬──────────────┬─────────────────┘
          │              │
    assigns task   assigns task
          │              │
          ▼              ▼
   ┌──────────┐   ┌──────────┐
   │ WORKER A │   │ WORKER B │
   │ Specialist│  │ Specialist│
   │ own ctx  │   │ own ctx  │
   └──────────┘   └──────────┘
```

The supervisor's context is deliberately thin — it sees task status and high-level results, not raw detail. This keeps the supervisor focused on coordination.

### Pattern 2: Peer-to-Peer

```
┌──────────────┐         ┌──────────────┐
│   AGENT A    │ ──────► │   AGENT B    │
│ own context  │         │ own context  │
└──────────────┘ ◄────── └──────────────┘
       │                        │
       └──────────┬─────────────┘
               shared
              message
               board
```

Agents communicate through a shared message board. Each agent's context is private; messages are the only interface. Good for collaborative tasks where the next step depends on what another agent found.

### Pattern 3: Pipeline

```
INPUT → [Agent A] → structured output → [Agent B] → structured output → [Agent C] → RESULT
          Search         search results     Analysis      insights          Writing     report
```

Each agent receives only the structured output of the previous stage. Clean, predictable, easy to debug. Best for well-defined workflows with sequential dependencies.

---

## Multi-Agent Research System

Let's build a concrete three-agent research pipeline: Searcher → Analyst → Writer.

```python
from dataclasses import dataclass
import json


@dataclass
class ResearchRequest:
    topic: str
    depth: str = "moderate"     # "shallow", "moderate", "deep"
    output_format: str = "report"


@dataclass
class SearchResults:
    query: str
    results: list[dict]
    total_found: int


@dataclass
class AnalysisOutput:
    key_findings: list[str]
    confidence: float           # 0.0 - 1.0
    data_gaps: list[str]
    sources_used: int


class SearcherAgent:
    """
    Agent 1: Specialized in web search and source gathering.
    Context: search APIs, query formulation expertise, source credibility heuristics.
    Does NOT know about analysis or writing.
    """

    def __init__(self, llm: Callable, search_tool: Callable):
        self.llm = llm
        self.search_tool = search_tool
        self._context_stats = {"calls": 0, "total_tokens": 0}

    def _build_context(self, request: ResearchRequest) -> list[dict]:
        """Searcher's context is focused entirely on search strategy."""
        return [
            {
                "role": "system",
                "content": (
                    "You are a research specialist. Your only job is to gather high-quality "
                    "information on a given topic. Generate 2-3 targeted search queries, "
                    "then synthesize the results into a structured findings document.\n"
                    "Output format: JSON with keys 'queries_used', 'findings', 'sources'."
                ),
            },
            {
                "role": "user",
                "content": f"Research topic: {request.topic}\nDepth: {request.depth}",
            },
        ]

    def run(self, request: ResearchRequest) -> SearchResults:
        context = self._build_context(request)
        self._context_stats["calls"] += 1
        self._context_stats["total_tokens"] += sum(len(m["content"]) // 4 for m in context)

        # Simulate multi-query search
        queries = [
            f"{request.topic} overview",
            f"{request.topic} latest research 2024",
            f"{request.topic} practical applications",
        ]

        all_results = []
        for q in queries[:2 if request.depth == "shallow" else 3]:
            result = self.search_tool(query=q, num_results=3)
            all_results.append({"query": q, "raw_result": result})

        return SearchResults(
            query=request.topic,
            results=all_results,
            total_found=len(all_results) * 3,
        )


class AnalystAgent:
    """
    Agent 2: Specialized in extracting insights from raw research.
    Context: analytical frameworks, the search results (structured), no user context.
    Does NOT see the original user request or the writer's instructions.
    """

    def __init__(self, llm: Callable):
        self.llm = llm

    def _build_context(self, search_results: SearchResults) -> list[dict]:
        """Analyst's context: analytical framing + just the structured search output."""
        return [
            {
                "role": "system",
                "content": (
                    "You are a research analyst. You receive search results and extract "
                    "key insights, patterns, and data gaps. Be concise and evidence-based.\n"
                    "Output: JSON with 'key_findings' (list), 'confidence' (0-1 float), "
                    "'data_gaps' (list), 'sources_used' (int)."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Analyze these research results for: {search_results.query}\n\n"
                    f"Results summary: {search_results.total_found} sources found.\n"
                    f"Raw data:\n{json.dumps(search_results.results[:3], indent=2)[:2000]}"
                ),
            },
        ]

    def run(self, search_results: SearchResults) -> AnalysisOutput:
        context = self._build_context(search_results)
        # In production: response = self.llm(context); parse JSON
        # Simulating structured output:
        return AnalysisOutput(
            key_findings=[
                f"Finding 1: Primary patterns identified in '{search_results.query}'",
                "Finding 2: Consistent methodology across 70% of sources",
                "Finding 3: Emerging trend in practical applications",
            ],
            confidence=0.78,
            data_gaps=["Longitudinal studies lacking", "Non-English sources not covered"],
            sources_used=search_results.total_found,
        )


class WriterAgent:
    """
    Agent 3: Specialized in producing clear written output.
    Context: writing guidelines, the analysis output (structured), output format requirements.
    Does NOT see raw search results or internal analysis reasoning.
    """

    def __init__(self, llm: Callable):
        self.llm = llm

    def _build_context(
        self,
        topic: str,
        analysis: AnalysisOutput,
        output_format: str,
    ) -> list[dict]:
        """Writer's context: only what's needed to write — structured insights, not raw data."""
        findings_text = "\n".join(f"- {f}" for f in analysis.key_findings)
        gaps_text = "\n".join(f"- {g}" for g in analysis.data_gaps)

        return [
            {
                "role": "system",
                "content": (
                    f"You are a technical writer. Produce a {output_format} based on "
                    "structured research findings. Write clearly for a technical audience. "
                    "Acknowledge data gaps honestly. Do not invent information."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Topic: {topic}\n"
                    f"Confidence level: {analysis.confidence:.0%}\n"
                    f"Sources analyzed: {analysis.sources_used}\n\n"
                    f"Key Findings:\n{findings_text}\n\n"
                    f"Data Gaps:\n{gaps_text}\n\n"
                    f"Please write the {output_format}."
                ),
            },
        ]

    def run(self, topic: str, analysis: AnalysisOutput, output_format: str) -> str:
        context = self._build_context(topic, analysis, output_format)
        # In production: return self.llm(context)
        return (
            f"# Research Report: {topic}\n\n"
            f"*Confidence: {analysis.confidence:.0%} | Sources: {analysis.sources_used}*\n\n"
            "## Key Findings\n\n"
            + "\n".join(f"- {f}" for f in analysis.key_findings)
            + "\n\n## Limitations\n\n"
            + "\n".join(f"- {g}" for g in analysis.data_gaps)
        )


class ResearchPipeline:
    """
    Orchestrates the three-agent pipeline.
    The orchestrator manages handoffs but never merges the agents' contexts.
    """

    def __init__(self, searcher: SearcherAgent, analyst: AnalystAgent, writer: WriterAgent):
        self.searcher = searcher
        self.analyst = analyst
        self.writer = writer

    def run(self, request: ResearchRequest) -> str:
        print(f"[Pipeline] Starting research on: {request.topic}")

        # Stage 1: Search (isolated context)
        print("[Pipeline] Stage 1: Searching...")
        search_results = self.searcher.run(request)
        print(f"[Pipeline] Found {search_results.total_found} sources")

        # Stage 2: Analyze (isolated context — receives structured SearchResults, not raw context)
        print("[Pipeline] Stage 2: Analyzing...")
        analysis = self.analyst.run(search_results)
        print(f"[Pipeline] Analysis complete. Confidence: {analysis.confidence:.0%}")

        # Stage 3: Write (isolated context — receives structured AnalysisOutput, not raw search data)
        print("[Pipeline] Stage 3: Writing...")
        report = self.writer.run(request.topic, analysis, request.output_format)
        print("[Pipeline] Report complete.")

        return report


# --- Run the pipeline ---

def mock_llm(messages):
    return '{"status": "simulated"}'

pipeline = ResearchPipeline(
    searcher=SearcherAgent(llm=mock_llm, search_tool=web_search),
    analyst=AnalystAgent(llm=mock_llm),
    writer=WriterAgent(llm=mock_llm),
)

# report = pipeline.run(ResearchRequest(
#     topic="Context window management techniques for large language models",
#     depth="moderate",
#     output_format="report",
# ))
# print(report)
```

---

## Context Engineering Decisions That Make Agents Reliable

The difference between a demo that works once and a production agent that works reliably comes down to a handful of deliberate context engineering choices.

### 1. Explicit Format Instructions Beat Implicit Expectations

**Brittle:**
```python
system_prompt = "You are a helpful agent that uses tools to answer questions."
```

**Reliable:**
```python
system_prompt = """You are a research agent. Follow this exact format:

Thought: [your reasoning, 1-3 sentences]
Action: [exact tool name from the list below]
Action Input: {"param_name": "param_value"}

After receiving an Observation, repeat the Thought/Action cycle.
When ready to answer:
Final Answer: [your answer]

Available tools:
- web_search: {"query": string, "num_results": int}
- read_file: {"path": string}
"""
```

Explicit format instructions reduce parse failures by an order of magnitude.

### 2. Budget the Context Window Explicitly

Don't fill the context and hope for the best. Allocate deliberately:

```python
CONTEXT_BUDGET = {
    "system_prompt": 800,          # Fixed cost
    "short_term_memory": 1000,     # Recent turns
    "long_term_memory": 600,       # Retrieved memories
    "current_task": 200,           # The user's request
    "reasoning_trace": 1500,       # Thought/Action/Observation history
    "available_for_response": 900, # Headroom for generation
}
# Total: ~5000 tokens — leaves room even on 8K-window models
```

### 3. Compress Old Reasoning Traces

Don't let the context fill up with old thoughts. After N steps, compress:

```python
def compress_reasoning_trace(steps: list[dict], llm: Callable) -> str:
    """Compress completed Thought/Action/Observation cycles into a summary."""
    if len(steps) < 4:
        return "\n".join(s["content"] for s in steps)

    summary_prompt = [
        {
            "role": "system",
            "content": (
                "Compress the following agent reasoning steps into a 3-5 bullet summary. "
                "Keep: key decisions made, tools used, important findings. "
                "Drop: intermediate reasoning, failed attempts, verbose observations."
            ),
        },
        {
            "role": "user",
            "content": "\n".join(s["content"] for s in steps),
        },
    ]
    compressed = llm(summary_prompt)
    return f"<compressed_history>\n{compressed}\n</compressed_history>"
```

### 4. Handle Errors as First-Class Context

When a tool fails, most agents loop helplessly. Make errors informative:

```python
def enrich_error_for_context(tool_name: str, error: Exception, attempt: int) -> str:
    """Transform exceptions into actionable context for the model."""
    suggestions = {
        "ConnectionError": "The service may be temporarily unavailable. Try again or use an alternative tool.",
        "FileNotFoundError": "The file path may be incorrect. List the directory first to confirm the path.",
        "JSONDecodeError": "The response wasn't valid JSON. Try requesting plain text instead.",
        "TimeoutError": "The request timed out. Try a more specific query to reduce response size.",
    }
    error_type = type(error).__name__
    suggestion = suggestions.get(error_type, "Try a different approach or simplify your request.")

    return (
        f"<tool_result tool='{tool_name}' status='error' attempt='{attempt}'>\n"
        f"Error: {error_type}: {str(error)}\n"
        f"Suggestion: {suggestion}\n"
        f"</tool_result>"
    )
```

### 5. Include Context Freshness Timestamps

The model can't know if data is stale unless you tell it:

```python
from datetime import datetime, timedelta

def add_freshness_metadata(content: str, retrieved_at: datetime) -> str:
    age = datetime.utcnow() - retrieved_at
    if age < timedelta(hours=1):
        freshness = "fresh (< 1 hour old)"
    elif age < timedelta(days=1):
        freshness = f"recent ({int(age.total_seconds() / 3600)}h old)"
    else:
        freshness = f"potentially stale ({age.days} days old)"

    return f"[Data freshness: {freshness}]\n{content}"
```

---

## Debugging Agent Context Issues

When an agent fails, the root cause is almost always in the context. Here's a systematic approach.

### The Context Inspection Pattern

```python
class DebugReActAgent(ReActAgent):
    """
    Drop-in replacement for ReActAgent with full context inspection.
    Use this during development, then switch to ReActAgent in production.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.context_snapshots: list[dict] = []
        self.failure_patterns: list[str] = []

    def _analyze_context_health(self, context: list[dict], step: int) -> dict:
        """Snapshot and analyze the context at each step."""
        total_chars = sum(len(m["content"]) for m in context)
        estimated_tokens = total_chars // 4

        snapshot = {
            "step": step,
            "message_count": len(context),
            "estimated_tokens": estimated_tokens,
            "roles": [m["role"] for m in context],
            "content_preview": {
                i: m["content"][:100] + "..." for i, m in enumerate(context)
            },
        }

        # Flag potential issues
        issues = []
        if estimated_tokens > 6000:
            issues.append(f"HIGH TOKEN COUNT: {estimated_tokens} tokens at step {step}")
        tool_errors = sum(1 for m in context if "status='error'" in m.get("content", ""))
        if tool_errors > 2:
            issues.append(f"REPEATED TOOL FAILURES: {tool_errors} errors in context")
        assistant_msgs = [m for m in context if m["role"] == "assistant"]
        if len(assistant_msgs) > 2 and len(set(m["content"][:50] for m in assistant_msgs[-3:])) == 1:
            issues.append("POSSIBLE LOOP: Last 3 assistant messages are identical")

        snapshot["issues"] = issues
        if issues:
            self.failure_patterns.extend(issues)

        self.context_snapshots.append(snapshot)
        return snapshot

    def print_debug_report(self):
        """Print a full debug report after a run."""
        print("\n" + "="*60)
        print("AGENT CONTEXT DEBUG REPORT")
        print("="*60)
        print(f"Total steps: {len(self.context_snapshots)}")
        print(f"Issues detected: {len(self.failure_patterns)}")

        for snap in self.context_snapshots:
            print(f"\nStep {snap['step']}: {snap['estimated_tokens']} tokens, "
                  f"{snap['message_count']} messages")
            if snap["issues"]:
                for issue in snap["issues"]:
                    print(f"  ⚠ {issue}")

        if self.failure_patterns:
            print("\nAll Issues Found:")
            for p in set(self.failure_patterns):
                print(f"  - {p}")
```

### Common Failure Modes and Fixes

| Symptom | Root Cause | Fix |
|---------|-----------|-----|
| Agent loops on same action | Tool error fills context; model confused | Add attempt counter; change strategy after N failures |
| Final answer is vague | Observation data is too compressed | Increase `max_output_chars` for key tools |
| Agent ignores tool results | Tool result format not recognized | Use consistent XML tag wrapping; add format to system prompt |
| Context exceeds limit mid-task | No budget management | Add compression after step N; limit STM window |
| Agent "forgets" earlier information | No summarization of old cycles | Compress and summarize completed cycles |
| Injection from web content | Unsanitized tool results | Apply `ResultSanitizer` from Chapter 05 |

---

## Exercises

**Exercise 1: Build the Full ReAct Loop**
Take the `ReActAgent` class above and connect it to a real LLM API (OpenAI, Anthropic, or any compatible endpoint). Add one real tool (e.g., actual `requests`-based web search). Run it on 5 different tasks and observe the context at each step.

**Exercise 2: Memory Ablation Study**
Run the same task with `MemoryEnhancedReActAgent` under three conditions:
1. No memory (fresh context each time)
2. Short-term memory only
3. Short-term + long-term memory

Measure: does the agent make redundant tool calls? Does it recall relevant context? Compare the contexts at step 1 across the three conditions.

**Exercise 3: Break the Pipeline**
In the `ResearchPipeline`, deliberately introduce a failure at the `AnalystAgent` stage (have it return empty findings). How does the `WriterAgent` handle the empty input? Add error handling so the pipeline degrades gracefully rather than producing nonsense.

**Exercise 4: Orchestrator vs. Pipeline**
The research system uses a pipeline pattern. Refactor it to use a supervisor pattern instead: a `SupervisorAgent` that decides at runtime whether to call the searcher, analyst, or writer (and in what order). Compare: when does each pattern perform better?

**Exercise 5: Context Compression**
Implement the `compress_reasoning_trace` function using a real LLM call. Run an agent for 8 steps, then compress the first 5 steps and continue. Verify that the agent still produces correct output after compression. Measure the token savings.

**Exercise 6: Debugging Practice**
Intentionally break an agent in three ways: (a) incorrect tool name in system prompt, (b) tool that always returns an error, (c) system prompt with contradictory instructions. Use `DebugReActAgent` to identify each failure from the context inspection output.

---

## Key Takeaways

- **Agents are context loops.** Every observation, tool result, and thought is a context mutation. Understanding agents means understanding how context evolves over the loop.

- **ReAct is the foundation.** Interleaving Thought/Action/Observation in the context is what makes agents legible, debuggable, and capable of multi-step reasoning. No framework required — pure Python and an LLM call is enough.

- **Memory is stratified.** Working memory (context window), short-term memory (conversation buffer), long-term memory (vector store), and episodic memory (specific experiences) are four distinct systems. Match the memory type to the use case.

- **Tool design is context design.** A tool that returns 10,000 tokens of raw data is a liability. A tool that returns 500 tokens of structured, relevant output is an asset. Design tools with their context footprint in mind.

- **Multi-agent context isolation is load-bearing.** In a multi-agent system, each agent's context should be focused on its specialty. Agents communicate through structured messages, not shared memory. This is what makes the system predictable and debuggable.

- **The pipeline pattern is underrated.** Supervisor patterns get more attention, but sequential pipelines with well-defined stage interfaces are easier to build, test, and debug — and handle the majority of real-world workflows.

- **Context engineering is the difference between brittle and reliable.** Explicit format instructions, budget allocation, trace compression, graceful error handling, and freshness metadata are not extras — they're what make agents production-ready.

- **Debug by inspecting context, not just output.** When an agent fails, the answer is almost always in the context. Build inspection tooling from day one.

---

*Previous: [Chapter 05 — Context Isolation](../05-context-isolation/README.md)*
