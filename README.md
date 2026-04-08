<p align="center">
  <img src="assets/roadmap.svg" alt="Context Engineering Learning Path" width="800">
</p>

<h1 align="center">Context Engineering Guide</h1>

<p align="center">
  <strong>The complete guide to the #1 skill in AI engineering — from fundamentals to production.</strong>
</p>

<p align="center">
  <a href="#chapters"><img src="https://img.shields.io/badge/chapters-10-blue?style=flat-square" alt="Chapters"></a>
  <a href="code/"><img src="https://img.shields.io/badge/projects-5-green?style=flat-square" alt="Projects"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-brightgreen?style=flat-square" alt="License"></a>
  <a href="https://github.com/mmm-byte/context-engineering-guide"><img src="https://img.shields.io/github/stars/mmm-byte/context-engineering-guide?style=social" alt="Stars"></a>
</p>

<p align="center">
  <em>"Prompt engineering is how you talk to a model. Context engineering is how you <strong>think</strong> for a model."</em>
</p>

---

## Why Context Engineering?

Every AI engineer writes prompts. But the engineers who build AI applications that actually **work in production** — they do something different. They engineer the **entire context**: what information goes in, how it's structured, what's prioritized, and what's excluded.

This is **context engineering** — the discipline of designing and managing the information provided to an LLM at inference time. It's the #1 skill that separates demo-quality AI apps from production-quality ones.

```
Prompt Engineering:    "Summarize this document"
Context Engineering:   What document? Which parts? What does the user already know?
                       What format do they need? What's the token budget?
                       What should the model prioritize? What should it ignore?
```

This guide teaches you the complete skill — from foundations to production — through **working code you can run today**.

## Who This Is For

- **Developers** building AI-powered applications
- **Engineers** preparing for AI/ML engineering interviews
- **Teams** adopting RAG, agents, or LLM-based features
- **Anyone** who wants to understand how production AI systems actually work

**Prerequisites:** Python basics and basic familiarity with LLM APIs (OpenAI, Anthropic, or Ollama).

## Chapters

| # | Chapter | What You'll Learn |
|---|---------|-------------------|
| 00 | [**Introduction**](chapters/00-introduction/) | What context engineering is, why it matters, the 4 core patterns |
| 01 | [**Foundations**](chapters/01-foundations/) | How LLMs process context, token economics, the "lost in the middle" problem |
| 02 | [**Context Writing**](chapters/02-context-writing/) | System prompts, dynamic injection, few-shot selection, structured output |
| 03 | [**Context Selection (RAG)**](chapters/03-context-selection-rag/) | Embeddings, vector databases, retrieval, reranking, hybrid search |
| 04 | [**Context Compression**](chapters/04-context-compression/) | Summarization, sliding windows, token budgeting, map-reduce |
| 05 | [**Context Isolation**](chapters/05-context-isolation/) | Multi-agent boundaries, permission systems, sandboxing, fan-out/fan-in |
| 06 | [**AI Agents & Context**](chapters/06-agents-and-context/) | ReAct agents, memory systems, tool use, multi-agent orchestration |
| 07 | [**MCP (Model Context Protocol)**](chapters/07-mcp-model-context-protocol/) | Building MCP servers/clients, tools, resources, context routing |
| 08 | [**Production Patterns**](chapters/08-production-patterns/) | Caching, cost optimization, evaluation, monitoring, reliability |
| 09 | [**Projects**](chapters/09-projects/) | 5 complete projects applying everything you've learned |

## The 4 Core Patterns

Every context engineering technique falls into one of four patterns:

```
┌─────────────────────────────────────────────────────────────┐
│                    CONTEXT ENGINEERING                       │
├──────────────┬──────────────┬──────────────┬───────────────┤
│    WRITE     │    SELECT    │   COMPRESS   │    ISOLATE    │
│              │              │              │               │
│ Craft the    │ Retrieve the │ Fit more     │ Separate      │
│ instructions │ right info   │ signal into  │ concerns      │
│ and examples │ at runtime   │ fewer tokens │ across agents │
│              │              │              │               │
│ • System     │ • RAG        │ • Summarize  │ • Multi-agent │
│   prompts    │ • Search     │ • Prune      │ • Sandboxing  │
│ • Few-shot   │ • Tool calls │ • Budget     │ • Permissions │
│ • Templates  │ • Reranking  │ • Map-reduce │ • Fan-out     │
└──────────────┴──────────────┴──────────────┴───────────────┘
```

## Projects

Each project applies multiple patterns from the guide:

| Project | Patterns Used | Code |
|---------|--------------|------|
| Smart Document Q&A | Select, Compress, Write | [`code/rag-pipeline/`](code/rag-pipeline/) |
| AI Research Agent | Select, Write, Compress | [`code/agent-memory/`](code/agent-memory/) |
| Multi-Agent Code Reviewer | Isolate, Write, Compress | [`code/multi-agent/`](code/multi-agent/) |
| MCP Personal Assistant | Select, Isolate, Write | [`code/mcp-server/`](code/mcp-server/) |
| Context Optimizer | Compress, Select, Write | [`code/context-optimizer/`](code/context-optimizer/) |

## Quick Start

```bash
# Clone the repo
git clone https://github.com/mmm-byte/context-engineering-guide.git
cd context-engineering-guide

# Start reading
# Open chapters/00-introduction/README.md

# Run a project
cd code/rag-pipeline
pip install chromadb sentence-transformers httpx
python main.py
```

All code works with **Ollama** (free, local) or any OpenAI-compatible API.

## How to Use This Guide

**Sequential learner?** Start at Chapter 00 and work through in order. Each chapter builds on the previous one.

**Need something specific?** Jump to the chapter you need:
- Building a RAG system? → [Chapter 03](chapters/03-context-selection-rag/)
- Building AI agents? → [Chapter 06](chapters/06-agents-and-context/)
- Going to production? → [Chapter 08](chapters/08-production-patterns/)
- Want hands-on projects? → [Chapter 09](chapters/09-projects/)

**Preparing for interviews?** Focus on Chapters 03 (RAG), 06 (Agents), and 08 (Production). These cover the topics most asked in AI engineering interviews.

## Contributing

Found an error? Want to add an example? Contributions welcome! See [CONTRIBUTING.md](CONTRIBUTING.md).

## Star History

If this guide helped you, consider giving it a ⭐ — it helps others find it.

## License

[MIT](LICENSE) — use it however you want. Attribution appreciated but not required.

---

<p align="center">
  <strong>Built by <a href="https://github.com/mmm-byte">Zenith</a></strong><br>
  <em>Learn by building. Ship to production.</em>
</p>
