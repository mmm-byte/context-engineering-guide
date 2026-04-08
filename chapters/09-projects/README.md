# Chapter 09: Capstone Projects

You have spent eight chapters building a mental model of context engineering — understanding the
window, shaping inputs, managing memory, orchestrating agents, designing MCP servers, and
optimizing costs. This chapter brings everything together through five capstone projects. Each
project is a realistic, self-contained system that you can run, extend, and adapt for production.

Work through them in order the first time: each project introduces patterns that later ones reuse.
Return to individual projects whenever you need a reference implementation.

---

## How This Chapter Is Organized

Each section covers one project:

- **What it builds** — the concrete artifact you walk away with
- **Skills exercised** — which context-engineering concepts it demonstrates
- **Architecture** — an ASCII diagram of the main components and data flows
- **Code location** — where to find the runnable implementation
- **Key design decisions** — the choices that matter and why

All five implementations live in `code/` and share a common convention: they use `httpx` for API
calls (no vendor SDK lock-in), work with any OpenAI-compatible endpoint including Ollama, and list
their `pip` dependencies in a comment at the top of each file.

---

## Project 1 — Smart Document Q&A

### What It Builds

A retrieval-augmented generation system that ingests a set of documents, stores them in a local
vector database, and answers natural-language questions with grounded, cited responses. A
conversation memory layer lets users ask follow-up questions without restating context.

### Skills Exercised

- **Chunking strategy** — splitting documents at semantic boundaries rather than fixed character
  counts so that each chunk is independently meaningful
- **Embedding and retrieval** — encoding chunks and queries into the same vector space, then
  fetching the top-k most relevant passages
- **Reranking** — applying a cross-encoder pass over retrieved candidates to improve precision
  before injecting them into the prompt
- **Conversation memory** — maintaining a rolling summary of prior turns so the model can resolve
  pronouns and follow-up references
- **Context assembly** — combining system instructions, retrieved passages, conversation history,
  and the user question within a token budget

### Architecture

```
Documents
    │
    ▼
┌─────────────┐     chunk()     ┌─────────────────┐
│  Document   │ ─────────────►  │  Chunk Store    │
│  Loader     │                 │  (in-memory or  │
└─────────────┘                 │   ChromaDB)     │
                                └────────┬────────┘
                                         │  embed()
                                         ▼
                                ┌─────────────────┐
                                │  Vector Index   │
                                └────────┬────────┘
                                         │
User Query ──────────────────────────────┤
                                         │  retrieve(query, k=10)
                                         ▼
                                ┌─────────────────┐
                                │    Reranker     │  cross-encoder
                                └────────┬────────┘
                                         │  top-3 passages
                                         ▼
┌─────────────┐   conversation  ┌─────────────────┐
│   Memory    │ ──────────────► │ Context Builder │
│  (rolling   │                 │  (budget-aware) │
│   summary)  │                 └────────┬────────┘
└─────────────┘                          │  assembled prompt
                                         ▼
                                ┌─────────────────┐
                                │   LLM (via      │
                                │   httpx)        │
                                └────────┬────────┘
                                         │  answer + citations
                                         ▼
                                     Response
```

### Code Location

`code/rag-pipeline/main.py`

### Key Design Decisions

**Semantic chunking over fixed windows.** Splitting at sentence and paragraph boundaries
preserves the unit of meaning. A chunk that ends mid-sentence forces the model to reconstruct
context that was never provided.

**Reranking as a second retrieval pass.** Embedding-based retrieval maximizes recall; a
cross-encoder reranker maximizes precision. Running reranking only on the top-10 retrieved
candidates keeps latency low while improving the quality of what enters the context window.

**Rolling conversation summary instead of full history.** Appending every prior turn verbatim
would exhaust the context budget quickly. Summarizing older turns into a compact paragraph
preserves intent without the token cost.

---

## Project 2 — AI Research Agent

### What It Builds

An autonomous research agent that accepts a research question, uses web search and paper-reading
tools to gather information, stores findings in a long-term memory store, and synthesizes a
structured report. It implements the ReAct (Reason + Act) loop and uses a two-tier memory
architecture.

### Skills Exercised

- **ReAct loop** — alternating between Thought, Action, and Observation steps until the agent
  decides it has enough information
- **Tool use** — calling external tools (search, fetch URL, read PDF) and integrating results
- **Working memory** — the active context window holding the current reasoning trace
- **Long-term memory** — a persistent vector store of prior research findings that the agent
  queries before calling external tools (avoiding redundant searches)
- **Memory injection** — retrieving relevant past findings and prepending them to the current
  context before each reasoning step

### Architecture

```
Research Question
        │
        ▼
┌───────────────────────────────────────────────┐
│                ReAct Loop                     │
│                                               │
│  ┌─────────┐   ┌──────────┐   ┌───────────┐  │
│  │  Think  │──►│   Act    │──►│  Observe  │  │
│  │(reason) │   │(tool     │   │(parse     │  │
│  │         │◄──│ dispatch)│◄──│ result)   │  │
│  └─────────┘   └──────────┘   └───────────┘  │
│        │                                      │
│   [done?]─────────────────────────────────►  │
└───────────────────────────────────────────────┘
        │
        │ Working Memory (context window)
        │ ┌────────────────────────────────┐
        │ │ system prompt                  │
        │ │ injected long-term memories    │
        │ │ tool definitions               │
        │ │ reasoning trace (this session) │
        │ └────────────────────────────────┘
        │
        │ Long-Term Memory (vector store)
        │ ┌────────────────────────────────┐
        ├─┤ past research findings         │
        │ │ source URLs + summaries        │
        │ └────────────────────────────────┘
        │
        ▼
  Synthesized Report
```

### Code Location

`code/agent-memory/main.py`

### Key Design Decisions

**Memory-before-search.** Before each external tool call, the agent queries its long-term memory
for relevant prior findings. This prevents redundant API calls, reduces cost, and makes the agent's
behavior more consistent across sessions.

**Observation length limits.** Raw web pages can be tens of thousands of tokens. The agent
truncates observations to a configurable limit and stores the full content in long-term memory,
keeping the working context window clean.

**Explicit stop condition.** The ReAct loop terminates when the model emits a special `FINAL`
action rather than looping forever. A maximum-steps guard prevents runaway execution.

---

## Project 3 — Multi-Agent Code Reviewer

### What It Builds

A code review pipeline in which an orchestrator agent fans out review tasks to three specialist
agents — one focused on security, one on performance, and one on style/readability — then merges
their findings into a unified report. Each specialist operates with its own isolated context
containing only its domain knowledge.

### Skills Exercised

- **Context isolation** — each specialist agent receives only its domain-relevant system prompt and
  the code under review; specialists never see each other's reasoning
- **Fan-out / fan-in pattern** — the orchestrator dispatches subtasks in parallel and waits for
  all results before synthesizing
- **Role-based prompting** — system prompts that define narrow expert personas produce more focused
  and actionable output than a single general-purpose reviewer
- **Result merging** — the orchestrator must reconcile overlapping findings (e.g., a security issue
  that is also a performance issue) without duplication

### Architecture

```
Code Under Review
        │
        ▼
┌───────────────────┐
│   Orchestrator    │
│   Agent           │
│                   │
│  • parses input   │
│  • dispatches     │
│  • merges output  │
└──────┬────────────┘
       │
       ├─────────────────────────────────┐
       │                                 │
       ▼                                 ▼                        ▼
┌─────────────┐                 ┌─────────────┐         ┌─────────────────┐
│  Security   │                 │ Performance │         │  Style / Docs   │
│  Agent      │                 │  Agent      │         │  Agent          │
│             │                 │             │         │                 │
│ [isolated   │                 │ [isolated   │         │ [isolated       │
│  context]   │                 │  context]   │         │  context]       │
└──────┬──────┘                 └──────┬──────┘         └────────┬────────┘
       │                               │                          │
       └───────────────────────────────┴──────────────────────────┘
                                       │
                               Fan-in / Merge
                                       │
                                       ▼
                              Unified Review Report
```

### Code Location

`code/multi-agent/main.py`

### Key Design Decisions

**True context isolation.** Specialist agents are instantiated with separate conversation lists.
They cannot influence each other's reasoning, which prevents a verbose security report from
crowding out the performance agent's analysis.

**Structured output from specialists.** Each specialist returns JSON with a fixed schema
(`findings`, `severity`, `line_references`). This makes merging deterministic rather than relying
on the orchestrator to parse free-form prose.

**Deduplication in the orchestrator.** The orchestrator runs a final pass to identify findings
that multiple specialists flagged and collapses them into a single entry, noting which domains
agreed.

---

## Project 4 — MCP-Powered Personal Assistant

### What It Builds

A Model Context Protocol server that exposes calendar, email, and notes integrations as typed
tools and resources. A thin client connects to the server and demonstrates context-aware queries
that span multiple data sources — for example, "what do I have on my plate today?" drawing from
calendar events, unread emails, and open note todos simultaneously.

### Skills Exercised

- **MCP server structure** — registering tools, resources, and prompts in the standard protocol
  format
- **Tool composition** — a single user question can trigger multiple tool calls whose results are
  assembled into one context-aware response
- **Resource exposure** — surfacing structured data (calendar JSON, note content) as readable
  resources rather than calling tools for every read
- **Context-aware routing** — the assistant decides which tools to invoke based on the nature of
  the query rather than calling all tools every time

### Architecture

```
User Query
    │
    ▼
┌───────────────────┐        MCP Protocol (stdio / SSE)
│   MCP Client      │ ◄──────────────────────────────────────►
│   (LLM + logic)   │                                         │
└───────────────────┘                              ┌──────────┴──────────┐
                                                   │    MCP Server       │
                                                   │                     │
                                        ┌──────────┴──────────┐         │
                                        │    Tools            │         │
                                        │  • get_events()     │         │
                                        │  • create_event()   │         │
                                        │  • get_emails()     │         │
                                        │  • search_notes()   │         │
                                        └──────────┬──────────┘         │
                                                   │                     │
                                        ┌──────────┴──────────┐         │
                                        │    Resources        │         │
                                        │  • calendar://today │         │
                                        │  • notes://recent   │         │
                                        └─────────────────────┘         │
                                                   │                     │
                                                   └─────────────────────┘
```

### Code Location

`code/mcp-server/main.py`

### Key Design Decisions

**In-process mock data.** The server ships with realistic stub data for calendar, email, and notes
so you can run the full demo without any external accounts. Replacing the stubs with real API calls
is a one-function change in each tool handler.

**Typed tool schemas.** Every tool argument has a JSON Schema type annotation. This lets the model
produce correctly-shaped tool calls on the first attempt rather than requiring error-correction
rounds.

**Resource vs. tool distinction.** Frequently-read, read-only data (today's calendar, recent
notes) is exposed as a resource so the client can fetch it cheaply without consuming a tool-call
slot in the model's context.

---

## Project 5 — Context-Optimized Chatbot

### What It Builds

A production-grade chatbot loop with four optimization layers: token counting and budget
enforcement, conversation history compression, semantic caching (so identical or near-identical
questions skip the LLM entirely), and per-request cost estimation with a running session total.

### Skills Exercised

- **Token counting** — measuring context size before sending to the API to avoid truncation errors
- **Budget enforcement** — evicting the oldest turns when the context approaches the configured
  limit
- **Conversation compression** — periodically summarizing the oldest portion of the conversation
  into a compact paragraph to free up budget while preserving meaning
- **Semantic caching** — embedding each user query and comparing it against cached query/response
  pairs; returning cached responses for semantically similar queries above a similarity threshold
- **Cost tracking** — estimating input and output token costs per request and accumulating a
  session total

### Architecture

```
User Message
      │
      ▼
┌─────────────────────────────────────────────────────┐
│                  Optimization Pipeline               │
│                                                     │
│  1. Semantic Cache Check                            │
│     ┌──────────────┐                                │
│     │  embed(msg)  │──► similarity search           │
│     └──────────────┘    if hit → return cached      │
│                                    │                │
│  2. Token Budget Enforcement       │ (cache miss)   │
│     count tokens in history        │                │
│     evict oldest turns if needed   │                │
│                                    │                │
│  3. History Compression            │                │
│     if history > compress_threshold│                │
│     summarize oldest N turns       │                │
│                                    │                │
│  4. Assemble & Send                │                │
│     system + history + message ────┘                │
│     → LLM via httpx                                 │
│                                                     │
│  5. Cost Tracking                                   │
│     input_tokens × price_in                         │
│     output_tokens × price_out                       │
│     accumulate session_total                        │
└─────────────────────────────────────────────────────┘
      │
      ▼
 Response + cost metadata
      │
      ▼
  Cache Store  (embed response, store pair)
```

### Code Location

`code/context-optimizer/main.py`

### Key Design Decisions

**Summarize, don't truncate.** Blindly dropping old turns loses information the user expects the
model to remember. Summarizing preserves the semantic thread of the conversation at a fraction of
the token cost.

**Similarity threshold for cache hits.** The cache uses cosine similarity with a configurable
threshold (default 0.92). Below the threshold the query is treated as new; above it the cached
response is returned with a cache-hit flag. Tuning this threshold is the primary lever for
controlling cache precision vs. recall.

**Cost estimation is approximate.** Token counting uses a simple whitespace-and-punctuation
heuristic rather than requiring `tiktoken` as a dependency. The estimates are accurate to within
±5% for typical conversational text, which is sufficient for budget dashboards.

---

## Running the Projects

Each project is self-contained. Install its dependencies and run `python main.py`:

```bash
# Project 1 — RAG pipeline
cd code/rag-pipeline
pip install chromadb sentence-transformers httpx
python main.py

# Project 2 — Research agent
cd code/agent-memory
pip install httpx numpy
python main.py

# Project 3 — Multi-agent reviewer
cd code/multi-agent
pip install httpx
python main.py

# Project 4 — MCP server
cd code/mcp-server
pip install fastmcp httpx
python main.py

# Project 5 — Context optimizer
cd code/context-optimizer
pip install httpx numpy
python main.py
```

Set the environment variable `OPENAI_BASE_URL` to point at any OpenAI-compatible endpoint.
The default is `http://localhost:11434/v1` (Ollama). Set `OPENAI_API_KEY` if your endpoint
requires authentication.

```bash
export OPENAI_BASE_URL="https://api.openai.com/v1"
export OPENAI_API_KEY="sk-..."
export OPENAI_MODEL="gpt-4o-mini"   # optional, each file has a default
```

---

## What to Build Next

These five projects cover the most common context engineering patterns. From here, natural
extensions include:

- **Hybrid retrieval** — combining BM25 keyword search with dense vector retrieval in the RAG
  pipeline for better coverage on rare terms
- **Persistent agent memory** — replacing the in-memory vector store in the research agent with
  a database-backed store (SQLite + sqlite-vec, or Qdrant) so memory survives restarts
- **Streaming multi-agent output** — having the orchestrator stream partial results to the user
  as each specialist finishes, rather than waiting for all three
- **MCP authentication** — adding OAuth2 token handling to the MCP server so it connects to real
  Google Calendar or Gmail accounts
- **Evaluation harness** — building a test suite that measures RAG retrieval accuracy, agent
  success rate, cache hit rate, and average cost per query across all five projects

The patterns you have learned — context shaping, memory architecture, tool design, cost
optimization — transfer directly to any LLM application. The window is finite; everything else
is engineering.
