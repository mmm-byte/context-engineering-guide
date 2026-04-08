# Chapter 07: MCP — Model Context Protocol

> **What You'll Learn**
>
> - What the Model Context Protocol (MCP) is and why the entire AI industry converged on it
> - How MCP standardizes context flow between LLM applications and the tools/data they need
> - The three core MCP primitives: Tools, Resources, and Prompts
> - How to build a complete MCP server in Python using FastMCP
> - How to write an MCP client that discovers capabilities and injects context
> - How to route context intelligently using MCP in multi-model systems
> - Practical patterns for database queries, file access, and API integration
> - How to test your MCP servers reliably

---

## Why MCP Exists

Let's start with the problem. Before MCP, every AI application had to build its own integration layer from scratch. You wanted your LLM to query a database? Write a custom function, wrap it in a tool call format specific to OpenAI, or Anthropic, or Gemini — each with slightly different schemas. You wanted to switch providers? Rewrite everything.

Multiply this by dozens of tools, dozens of providers, and dozens of applications. The result was an integration hellscape: a Cartesian product of N applications × M tools = N×M custom integrations.

Anthropic recognized this pattern and, in late 2024, released the **Model Context Protocol** — an open standard that defines *how* LLM applications connect to external context sources. In early 2025, Anthropic donated MCP to the Linux Foundation, and OpenAI, Google, and Microsoft all announced adoption. It's now the de facto standard for context integration.

The protocol website describes MCP as "a common language for AI apps and tools to communicate." Think of it like USB-C: once the standard exists, any device can plug into any port. Any MCP-compatible tool can plug into any MCP-compatible host.

```
Before MCP                      After MCP
──────────────────────────────  ──────────────────────────────
App A ──→ OpenAI tools format   App A ──→ MCP Client ──→ MCP Server (DB)
App A ──→ Anthropic tools fmt   App B ──→ MCP Client ──→ MCP Server (FS)
App B ──→ OpenAI tools format   App C ──→ MCP Client ──→ MCP Server (API)
App B ──→ custom DB wrapper
App C ──→ custom file reader    Universal: any app, any tool, one protocol
```

From a context engineering perspective, MCP is significant because it **standardizes the context injection boundary** — the seam where external information enters the model's context window.

---

## The MCP Architecture

MCP defines three roles in every interaction:

```
┌─────────────────────────────────────────────────────────────────┐
│                        HOST                                     │
│   (The LLM Application: Claude Desktop, Cursor, your app...)   │
│                                                                 │
│   ┌─────────────────────────────────────────────────────────┐   │
│   │                    MCP CLIENT                           │   │
│   │   • Discovers servers                                   │   │
│   │   • Manages connections (stdio / HTTP+SSE)              │   │
│   │   • Translates between LLM and server                  │   │
│   │   • Injects tool results into context                  │   │
│   └──────────────┬──────────────────────────────────────────┘   │
└──────────────────│──────────────────────────────────────────────┘
                   │  JSON-RPC 2.0 (over stdio or HTTP)
         ┌─────────┴──────────┐
         │                    │
┌────────▼─────────┐ ┌────────▼─────────┐
│   MCP SERVER A   │ │   MCP SERVER B   │
│                  │ │                  │
│  Tools:          │ │  Tools:          │
│  • query_db      │ │  • read_file     │
│  • insert_row    │ │  • list_dir      │
│                  │ │                  │
│  Resources:      │ │  Resources:      │
│  • schema://     │ │  • file://       │
│                  │ │                  │
│  Prompts:        │ │  Prompts:        │
│  • sql_helper    │ │  • code_review   │
└──────────────────┘ └──────────────────┘
```

**Host**: The LLM application itself — Claude Desktop, an IDE plugin, or your custom app. The host is responsible for user interaction and deciding when to invoke MCP capabilities.

**Client**: Lives inside the host. Manages the lifecycle of connections to MCP servers, handles the JSON-RPC protocol, and bridges the gap between the LLM's tool-calling interface and the MCP server's API.

**Server**: A standalone process (or HTTP service) that exposes capabilities — tools, resources, and prompts — through the MCP protocol. Servers can be language-specific daemons, Docker containers, or remote HTTP services.

The transport layer is either:
- **stdio** (local servers): The client spawns the server as a subprocess and communicates via stdin/stdout. Simple and secure.
- **HTTP + SSE** (remote servers): The client connects over HTTP with Server-Sent Events for streaming. Suitable for networked or cloud-hosted servers.

---

## The Three MCP Primitives

Everything in MCP reduces to three primitives. Understanding these is understanding MCP.

### 1. Tools — Functions the LLM Can Call

Tools are the most familiar primitive. They're callable functions the model can invoke during a conversation — analogous to OpenAI's function calling or Anthropic's tool use, but standardized.

```python
# A tool is defined by its name, description, and input schema
{
    "name": "query_database",
    "description": "Execute a read-only SQL query against the analytics database",
    "inputSchema": {
        "type": "object",
        "properties": {
            "sql": {
                "type": "string",
                "description": "The SQL query to execute (SELECT only)"
            },
            "limit": {
                "type": "integer",
                "description": "Maximum rows to return",
                "default": 100
            }
        },
        "required": ["sql"]
    }
}
```

When the LLM calls a tool, MCP handles the invocation and returns a structured result that gets injected into the context as a `tool_result` message.

### 2. Resources — Data the LLM Can Read

Resources are URIs that expose data — think of them as a standardized read-only filesystem for the model. Unlike tools (which execute actions), resources are accessed declaratively.

```
resource://database/schema          # Current DB schema
resource://files/src/main.py        # Source file content  
resource://api/users/123            # API response
resource://metrics/last_7d          # Metrics snapshot
```

Resources support two access patterns:
- **Direct read**: The client fetches a resource and injects its content into context
- **Subscriptions**: The server pushes updates when a resource changes (useful for live data)

### 3. Prompts — Reusable Prompt Templates

Prompts are parameterized templates stored on the server. Instead of hardcoding prompts in your client, you define them once in the server and reuse them across applications.

```python
# Prompt definition
{
    "name": "sql_code_review",
    "description": "Review a SQL query for performance and correctness",
    "arguments": [
        {
            "name": "query",
            "description": "The SQL query to review",
            "required": True
        },
        {
            "name": "dialect",
            "description": "SQL dialect: postgres, mysql, sqlite",
            "required": False
        }
    ]
}
```

Prompts are powerful for teams: a single prompt engineer can improve templates in one place, and all applications that use that MCP server get the improvements automatically.

---

## Building an MCP Server from Scratch

Enough theory. Let's build a complete MCP server that exposes a SQLite database. We'll use **FastMCP**, which provides a clean decorator-based API on top of the lower-level MCP Python SDK.

### Project Setup

```bash
# Create a new project
mkdir mcp-analytics-server && cd mcp-analytics-server

# Install dependencies
pip install fastmcp sqlite3  # sqlite3 is in stdlib, but explicit is clear

# FastMCP wraps the official MCP Python SDK
# pip install fastmcp  (installs mcp as a dependency)
```

### The Complete Analytics MCP Server

```python
# server.py
"""
Analytics MCP Server
Exposes a SQLite database via Tools, Resources, and Prompts.
"""

import json
import sqlite3
from pathlib import Path
from typing import Optional

from fastmcp import FastMCP

# Initialize the FastMCP server with a name and description
mcp = FastMCP(
    name="analytics-server",
    instructions="""
    You have access to an analytics database containing user events, 
    product metrics, and session data. Use the tools to query data,
    the resources to inspect the schema, and the prompts to analyze results.
    Always respect the read-only constraint: no INSERT, UPDATE, or DELETE.
    """
)

# Database path — in production, this would come from an env var
DB_PATH = Path("analytics.db")


def get_connection() -> sqlite3.Connection:
    """Return a SQLite connection with row factory for dict-like access."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def setup_demo_db():
    """Create a demo database for testing."""
    conn = sqlite3.connect(DB_PATH)
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY,
            user_id TEXT NOT NULL,
            event_type TEXT NOT NULL,
            properties TEXT,  -- JSON blob
            created_at TEXT DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS users (
            id TEXT PRIMARY KEY,
            email TEXT,
            plan TEXT DEFAULT 'free',
            created_at TEXT DEFAULT (datetime('now'))
        );

        INSERT OR IGNORE INTO users VALUES 
            ('u1', 'alice@example.com', 'pro', '2024-01-15'),
            ('u2', 'bob@example.com', 'free', '2024-02-01'),
            ('u3', 'carol@example.com', 'enterprise', '2024-01-01');

        INSERT OR IGNORE INTO events (user_id, event_type, properties) VALUES
            ('u1', 'page_view', '{"page": "/dashboard"}'),
            ('u1', 'button_click', '{"button": "upgrade"}'),
            ('u2', 'page_view', '{"page": "/pricing"}'),
            ('u3', 'api_call', '{"endpoint": "/v1/query", "duration_ms": 142}');
    """)
    conn.commit()
    conn.close()


# ─────────────────────────────────────────────
# TOOLS
# ─────────────────────────────────────────────

@mcp.tool()
def query_database(sql: str, limit: int = 100) -> str:
    """
    Execute a read-only SQL SELECT query against the analytics database.
    Returns results as JSON. Maximum rows controlled by the limit parameter.
    Raises an error if the query contains data-modification statements.
    """
    # Safety check: block destructive operations
    normalized = sql.strip().upper()
    forbidden = ("INSERT", "UPDATE", "DELETE", "DROP", "CREATE", "ALTER", "TRUNCATE")
    if any(normalized.startswith(kw) for kw in forbidden):
        raise ValueError(f"Only SELECT queries are allowed. Got: {normalized[:50]}")

    # Inject LIMIT if not present
    if "LIMIT" not in normalized:
        sql = f"{sql.rstrip(';')} LIMIT {limit}"

    conn = get_connection()
    try:
        cursor = conn.execute(sql)
        rows = [dict(row) for row in cursor.fetchall()]
        return json.dumps({
            "rows": rows,
            "count": len(rows),
            "columns": [desc[0] for desc in cursor.description] if cursor.description else []
        }, indent=2, default=str)
    except sqlite3.Error as e:
        raise RuntimeError(f"Query failed: {e}") from e
    finally:
        conn.close()


@mcp.tool()
def get_table_schema(table_name: str) -> str:
    """
    Get the schema (columns and types) for a specific table.
    Useful before writing queries to understand the data model.
    """
    conn = get_connection()
    try:
        # SQLite's PRAGMA for table info
        cursor = conn.execute(f"PRAGMA table_info({table_name})")
        columns = [dict(row) for row in cursor.fetchall()]
        if not columns:
            raise ValueError(f"Table '{table_name}' not found")
        return json.dumps(columns, indent=2)
    finally:
        conn.close()


@mcp.tool()
def list_tables() -> str:
    """
    List all available tables in the analytics database.
    Call this first to understand what data is available.
    """
    conn = get_connection()
    try:
        cursor = conn.execute(
            "SELECT name, type FROM sqlite_master WHERE type IN ('table', 'view') ORDER BY name"
        )
        tables = [dict(row) for row in cursor.fetchall()]
        return json.dumps(tables, indent=2)
    finally:
        conn.close()


@mcp.tool()
def get_row_counts() -> str:
    """
    Get approximate row counts for all tables.
    Helpful for understanding data volume before running expensive queries.
    """
    conn = get_connection()
    try:
        cursor = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )
        tables = [row[0] for row in cursor.fetchall()]

        counts = {}
        for table in tables:
            count_cursor = conn.execute(f"SELECT COUNT(*) FROM {table}")  # noqa: S608
            counts[table] = count_cursor.fetchone()[0]

        return json.dumps(counts, indent=2)
    finally:
        conn.close()


# ─────────────────────────────────────────────
# RESOURCES
# ─────────────────────────────────────────────

@mcp.resource("database://schema")
def get_full_schema() -> str:
    """
    The complete database schema as CREATE TABLE statements.
    Inject this as context when the model needs to write complex SQL.
    """
    conn = get_connection()
    try:
        cursor = conn.execute(
            "SELECT name, sql FROM sqlite_master WHERE type='table' ORDER BY name"
        )
        tables = cursor.fetchall()
        schema_parts = [f"-- Table: {name}\n{sql};" for name, sql in tables if sql]
        return "\n\n".join(schema_parts)
    finally:
        conn.close()


@mcp.resource("database://sample/{table_name}")
def get_sample_rows(table_name: str) -> str:
    """
    Get 5 sample rows from a table for context on data shape and values.
    URI pattern: database://sample/users, database://sample/events, etc.
    """
    conn = get_connection()
    try:
        cursor = conn.execute(f"SELECT * FROM {table_name} LIMIT 5")  # noqa: S608
        rows = [dict(row) for row in cursor.fetchall()]
        return json.dumps({
            "table": table_name,
            "sample_rows": rows,
            "note": "These are the first 5 rows — use query_database for filtered results"
        }, indent=2, default=str)
    except sqlite3.Error as e:
        return json.dumps({"error": str(e)})
    finally:
        conn.close()


@mcp.resource("database://metrics/summary")
def get_metrics_summary() -> str:
    """
    A pre-computed summary of key business metrics.
    Refreshed on each access. Use for executive-level context.
    """
    conn = get_connection()
    try:
        metrics = {}

        # Total users by plan
        cursor = conn.execute("SELECT plan, COUNT(*) as count FROM users GROUP BY plan")
        metrics["users_by_plan"] = {row["plan"]: row["count"] for row in cursor.fetchall()}

        # Events in last 7 days (demo: all events since we have static data)
        cursor = conn.execute("SELECT event_type, COUNT(*) as count FROM events GROUP BY event_type")
        metrics["events_by_type"] = {row["event_type"]: row["count"] for row in cursor.fetchall()}

        # Total events
        cursor = conn.execute("SELECT COUNT(*) as total FROM events")
        metrics["total_events"] = cursor.fetchone()["total"]

        return json.dumps(metrics, indent=2)
    finally:
        conn.close()


# ─────────────────────────────────────────────
# PROMPTS
# ─────────────────────────────────────────────

@mcp.prompt()
def analyze_user_behavior(user_id: str, time_period: str = "last 30 days") -> str:
    """
    Generate a prompt for deep user behavior analysis.
    Pulls schema context automatically so the model can write precise SQL.
    """
    return f"""
You are analyzing user behavior for user_id = '{user_id}' over the {time_period}.

## Available Data
Use the `list_tables` tool to see all available tables, then `get_table_schema` 
to inspect columns before writing queries.

## Analysis Tasks
1. Query all events for this user and identify patterns
2. Calculate their engagement score (events per day)
3. Identify any anomalies or interesting behaviors
4. Compare their behavior to aggregate patterns across all users

## Output Format
Provide:
- A narrative summary (2-3 sentences)
- Key metrics in a table
- Top 3 insights with supporting data
- Recommended actions based on the data

Start by calling `list_tables` to understand the schema, then proceed with analysis.
"""


@mcp.prompt()
def sql_query_review(query: str, dialect: str = "sqlite") -> str:
    """
    Review a SQL query for correctness, performance, and best practices.
    """
    return f"""
Review the following {dialect.upper()} query for:

1. **Correctness**: Will it return the expected results?
2. **Performance**: Are there missing indexes? N+1 patterns? Full table scans?
3. **Security**: Any SQL injection risks or unsafe patterns?
4. **Readability**: Is it clear and maintainable?

```sql
{query}
```

For each issue found, provide:
- The specific problem
- Why it matters
- A corrected version

If the query looks good, explain why it's well-written.
"""


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    # Create demo database if it doesn't exist
    if not DB_PATH.exists():
        setup_demo_db()
        print(f"Created demo database at {DB_PATH}")

    # Run the server — stdio mode for local use, http for remote
    mcp.run()
```

Run it:

```bash
# Run locally (stdio transport — used when a client spawns this as subprocess)
python server.py

# Or explicitly:
python server.py --transport stdio

# For HTTP mode (useful for debugging and remote access):
python server.py --transport http --port 8080
```

---

## Building an MCP Client

Now let's write a client that connects to our server, discovers its capabilities, and uses them to build context for an LLM call.

```python
# client.py
"""
MCP Client that connects to our analytics server,
discovers capabilities, and uses them in an LLM conversation.
"""

import asyncio
import json
from contextlib import asynccontextmanager
from typing import Any

from anthropic import Anthropic
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


@asynccontextmanager
async def connect_to_server(server_script: str):
    """
    Context manager that launches an MCP server subprocess
    and yields a connected ClientSession.
    """
    server_params = StdioServerParameters(
        command="python",
        args=[server_script],
        env=None  # Inherit current environment
    )

    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            # Perform the MCP handshake
            await session.initialize()
            yield session


async def discover_capabilities(session: ClientSession) -> dict:
    """
    Ask the server what it can do.
    Returns a structured summary of tools, resources, and prompts.
    """
    # List available tools
    tools_response = await session.list_tools()
    tools = [
        {
            "name": tool.name,
            "description": tool.description,
            "schema": tool.inputSchema
        }
        for tool in tools_response.tools
    ]

    # List available resources
    resources_response = await session.list_resources()
    resources = [
        {
            "uri": str(resource.uri),
            "name": resource.name,
            "description": resource.description,
            "mime_type": resource.mimeType
        }
        for resource in resources_response.resources
    ]

    # List available prompts
    prompts_response = await session.list_prompts()
    prompts = [
        {
            "name": prompt.name,
            "description": prompt.description,
            "arguments": [
                {"name": arg.name, "required": arg.required}
                for arg in (prompt.arguments or [])
            ]
        }
        for prompt in prompts_response.prompts
    ]

    return {"tools": tools, "resources": resources, "prompts": prompts}


async def call_tool(session: ClientSession, name: str, arguments: dict) -> str:
    """Call an MCP tool and return the text result."""
    result = await session.call_tool(name, arguments)

    # MCP results can contain multiple content items
    text_parts = []
    for content in result.content:
        if hasattr(content, "text"):
            text_parts.append(content.text)

    return "\n".join(text_parts)


async def read_resource(session: ClientSession, uri: str) -> str:
    """Fetch an MCP resource and return its content."""
    result = await session.read_resource(uri)

    text_parts = []
    for content in result.contents:
        if hasattr(content, "text"):
            text_parts.append(content.text)

    return "\n".join(text_parts)


async def run_agentic_query(
    session: ClientSession,
    user_question: str,
    max_turns: int = 10
) -> str:
    """
    Run an agentic loop: give the LLM access to MCP tools and let it
    work autonomously until it has an answer.
    
    This is the core pattern for MCP-powered agents.
    """
    client = Anthropic()

    # Discover what tools are available
    capabilities = await discover_capabilities(session)

    # Convert MCP tool definitions to Anthropic's tool format
    anthropic_tools = [
        {
            "name": tool["name"],
            "description": tool["description"],
            "input_schema": tool["schema"]
        }
        for tool in capabilities["tools"]
    ]

    # Optionally pre-load a resource as context
    # (Inject the DB schema so the model writes better SQL on the first try)
    try:
        schema_context = await read_resource(session, "database://schema")
        system_prompt = f"""You are an analytics assistant with access to a database.

## Database Schema
```sql
{schema_context}
```

Answer questions by querying the database. Always show the SQL you used."""
    except Exception:
        system_prompt = "You are an analytics assistant with database access tools."

    messages = [{"role": "user", "content": user_question}]

    # Agentic loop
    for turn in range(max_turns):
        response = client.messages.create(
            model="claude-opus-4-5",
            max_tokens=4096,
            system=system_prompt,
            tools=anthropic_tools,
            messages=messages
        )

        # Add assistant response to message history
        messages.append({"role": "assistant", "content": response.content})

        # Check if we're done
        if response.stop_reason == "end_turn":
            # Extract final text response
            for block in response.content:
                if hasattr(block, "text"):
                    return block.text
            return "No text response generated."

        # Handle tool calls
        if response.stop_reason == "tool_use":
            tool_results = []

            for block in response.content:
                if block.type != "tool_use":
                    continue

                print(f"  → Calling tool: {block.name}({json.dumps(block.input)[:80]}...)")

                try:
                    result_text = await call_tool(session, block.name, block.input)
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result_text
                    })
                except Exception as e:
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": f"Error: {e}",
                        "is_error": True
                    })

            # Inject tool results back into context
            messages.append({"role": "user", "content": tool_results})

    return "Max turns reached without a final answer."


async def main():
    """Demonstrate the complete MCP client workflow."""
    print("Connecting to analytics MCP server...")

    async with connect_to_server("server.py") as session:
        # 1. Discover capabilities
        print("\n=== Server Capabilities ===")
        capabilities = await discover_capabilities(session)
        print(f"Tools available: {[t['name'] for t in capabilities['tools']]}")
        print(f"Resources available: {[r['uri'] for r in capabilities['resources']]}")
        print(f"Prompts available: {[p['name'] for p in capabilities['prompts']]}")

        # 2. Direct tool call (no LLM involved)
        print("\n=== Direct Tool Call ===")
        tables = await call_tool(session, "list_tables", {})
        print(f"Tables: {tables}")

        # 3. Read a resource
        print("\n=== Resource Read ===")
        summary = await read_resource(session, "database://metrics/summary")
        print(f"Metrics summary: {summary}")

        # 4. Full agentic query
        print("\n=== Agentic Query ===")
        question = "Which users are on the pro or enterprise plan, and what events have they triggered?"
        print(f"Question: {question}")
        answer = await run_agentic_query(session, question)
        print(f"\nAnswer:\n{answer}")


if __name__ == "__main__":
    asyncio.run(main())
```

### Key Insight: The Context Injection Point

Notice the pattern in `run_agentic_query`. There are two distinct context injection moments:

1. **Pre-injection** (before the first LLM call): We read `database://schema` as a resource and inject it into the system prompt. This gives the model the schema upfront, reducing tool calls and improving SQL quality.

2. **Dynamic injection** (during the agentic loop): Tool call results are injected as `tool_result` messages in the conversation history. This is MCP doing its primary job — flowing external context into the model at the right moment.

---

## Context Routing with MCP

In multi-model systems, you often want to route different context to different models. MCP makes this explicit.

```python
# context_router.py
"""
Route context intelligently based on query complexity and model capabilities.
"""

import asyncio
from dataclasses import dataclass
from enum import Enum
from typing import Optional

from anthropic import Anthropic


class QueryComplexity(Enum):
    SIMPLE = "simple"      # Single table lookup, use fast cheap model
    MODERATE = "moderate"  # Multi-table join, use balanced model
    COMPLEX = "complex"    # Multi-step analysis, use most capable model


@dataclass
class RoutingDecision:
    model: str
    max_tokens: int
    context_budget: int      # Max tokens for injected context
    tools_allowed: list[str] # Which MCP tools this route can use


ROUTING_TABLE = {
    QueryComplexity.SIMPLE: RoutingDecision(
        model="claude-haiku-4-5",
        max_tokens=1024,
        context_budget=2000,
        tools_allowed=["query_database", "list_tables"]
    ),
    QueryComplexity.MODERATE: RoutingDecision(
        model="claude-sonnet-4-5",
        max_tokens=2048,
        context_budget=8000,
        tools_allowed=["query_database", "list_tables", "get_table_schema", "get_row_counts"]
    ),
    QueryComplexity.COMPLEX: RoutingDecision(
        model="claude-opus-4-5",
        max_tokens=4096,
        context_budget=32000,
        tools_allowed=["query_database", "list_tables", "get_table_schema",
                       "get_row_counts"]
    ),
}


def classify_query(question: str) -> QueryComplexity:
    """
    Heuristic-based complexity classification.
    In production, you might use a fast LLM call for this.
    """
    question_lower = question.lower()

    # Signals of complexity
    complex_signals = [
        "analyze", "compare", "trend", "forecast", "anomaly",
        "correlation", "cohort", "funnel", "attribution"
    ]
    moderate_signals = [
        "join", "group", "aggregate", "summarize", "breakdown",
        "by user", "by day", "by week"
    ]

    if any(signal in question_lower for signal in complex_signals):
        return QueryComplexity.COMPLEX
    elif any(signal in question_lower for signal in moderate_signals):
        return QueryComplexity.MODERATE
    else:
        return QueryComplexity.SIMPLE


async def routed_query(session, question: str) -> dict:
    """
    Classify a question, select the appropriate route,
    and execute with the right model and context budget.
    """
    complexity = classify_query(question)
    route = ROUTING_TABLE[complexity]

    print(f"Query complexity: {complexity.value}")
    print(f"Routing to: {route.model} (context budget: {route.context_budget} tokens)")

    # Filter available tools based on route
    from client import discover_capabilities, call_tool, read_resource
    capabilities = await discover_capabilities(session)

    allowed_tools = [
        {
            "name": t["name"],
            "description": t["description"],
            "input_schema": t["schema"]
        }
        for t in capabilities["tools"]
        if t["name"] in route.tools_allowed
    ]

    # Execute with routed model
    client = Anthropic()
    messages = [{"role": "user", "content": question}]
    system = "You are an analytics assistant. Answer questions by querying the database."

    response = client.messages.create(
        model=route.model,
        max_tokens=route.max_tokens,
        system=system,
        tools=allowed_tools,
        messages=messages
    )

    return {
        "answer": response.content[-1].text if response.content else "",
        "model_used": route.model,
        "complexity": complexity.value,
        "input_tokens": response.usage.input_tokens,
        "output_tokens": response.usage.output_tokens
    }
```

---

## Real-World MCP Use Cases

### Use Case 1: Database Query Tool (shown above)

The analytics server above is a complete implementation. Key production additions:

```python
# Production hardening for database tools

import re
from functools import lru_cache

# Connection pooling
from queue import Queue
import threading

class ConnectionPool:
    def __init__(self, db_path: str, pool_size: int = 5):
        self._pool: Queue = Queue(maxsize=pool_size)
        self._lock = threading.Lock()
        for _ in range(pool_size):
            conn = sqlite3.connect(db_path, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            self._pool.put(conn)

    def acquire(self) -> sqlite3.Connection:
        return self._pool.get(timeout=5.0)

    def release(self, conn: sqlite3.Connection):
        self._pool.put(conn)


# Query result caching (TTL-based)
import time
from typing import Tuple

_query_cache: dict[str, Tuple[str, float]] = {}
CACHE_TTL = 60  # seconds

def cached_query(pool: ConnectionPool, sql: str) -> str:
    cache_key = sql.strip().lower()
    if cache_key in _query_cache:
        result, timestamp = _query_cache[cache_key]
        if time.time() - timestamp < CACHE_TTL:
            return result  # Cache hit

    # Cache miss — execute query
    conn = pool.acquire()
    try:
        cursor = conn.execute(sql)
        rows = [dict(row) for row in cursor.fetchall()]
        result = json.dumps({"rows": rows, "count": len(rows)}, default=str)
        _query_cache[cache_key] = (result, time.time())
        return result
    finally:
        pool.release(conn)
```

### Use Case 2: File System Access Server

```python
# filesystem_server.py
"""
MCP server that exposes the local filesystem safely.
Uses allowlist to prevent path traversal attacks.
"""

from pathlib import Path
import mimetypes
from fastmcp import FastMCP

mcp = FastMCP(
    name="filesystem-server",
    instructions="Provides read access to project source files."
)

# Allowlist: only expose these directories
ALLOWED_ROOTS = [
    Path("/home/user/workspace/myproject/src"),
    Path("/home/user/workspace/myproject/docs"),
]


def is_path_allowed(path: Path) -> bool:
    """Check if a path is within the allowed directories."""
    resolved = path.resolve()
    return any(
        str(resolved).startswith(str(root))
        for root in ALLOWED_ROOTS
    )


@mcp.tool()
def read_file(file_path: str) -> str:
    """
    Read a file's contents. Only files within the project directories
    are accessible. Returns content with line numbers for easy reference.
    """
    path = Path(file_path)
    if not is_path_allowed(path):
        raise PermissionError(f"Access denied: {file_path} is outside allowed directories")

    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    if not path.is_file():
        raise ValueError(f"Not a file: {file_path}")

    content = path.read_text(encoding="utf-8", errors="replace")

    # Add line numbers for precise references in LLM responses
    lines = content.splitlines()
    numbered = "\n".join(f"{i+1:4d} | {line}" for i, line in enumerate(lines))
    return f"File: {file_path}\nLines: {len(lines)}\n\n{numbered}"


@mcp.tool()
def list_directory(dir_path: str, pattern: str = "*") -> str:
    """
    List files in a directory. Supports glob patterns (e.g., '*.py').
    """
    path = Path(dir_path)
    if not is_path_allowed(path):
        raise PermissionError(f"Access denied: {dir_path}")

    if not path.is_dir():
        raise ValueError(f"Not a directory: {dir_path}")

    files = []
    for item in sorted(path.glob(pattern)):
        files.append({
            "name": item.name,
            "path": str(item),
            "type": "directory" if item.is_dir() else "file",
            "size_bytes": item.stat().st_size if item.is_file() else None,
        })

    return json.dumps(files, indent=2)


@mcp.tool()
def search_in_files(query: str, directory: str, file_pattern: str = "*.py") -> str:
    """
    Search for a text pattern across files in a directory.
    Returns matching lines with file path and line number context.
    """
    path = Path(directory)
    if not is_path_allowed(path):
        raise PermissionError(f"Access denied: {directory}")

    matches = []
    for file_path in path.rglob(file_pattern):
        if not is_path_allowed(file_path):
            continue
        try:
            content = file_path.read_text(encoding="utf-8", errors="replace")
            for i, line in enumerate(content.splitlines(), 1):
                if query.lower() in line.lower():
                    matches.append({
                        "file": str(file_path),
                        "line": i,
                        "content": line.strip()
                    })
        except Exception:
            continue

    return json.dumps({"query": query, "matches": matches, "total": len(matches)}, indent=2)


if __name__ == "__main__":
    mcp.run()
```

### Use Case 3: External API Integration

```python
# api_server.py
"""
MCP server wrapping a REST API.
Demonstrates authentication, rate limiting, and response normalization.
"""

import os
import time
from collections import deque
import httpx
from fastmcp import FastMCP

mcp = FastMCP(
    name="github-api-server",
    instructions="Access GitHub data: repositories, issues, pull requests, and contributors."
)

GITHUB_TOKEN = os.environ.get("GITHUB_TOKEN", "")
BASE_URL = "https://api.github.com"

# Simple rate limiter: max 30 requests per minute
_request_times: deque = deque(maxlen=30)


def rate_limited_get(url: str, params: dict = None) -> dict:
    """Make a rate-limited authenticated GET request to GitHub API."""
    # Check rate limit
    now = time.time()
    if len(_request_times) == 30:
        oldest = _request_times[0]
        if now - oldest < 60:
            wait_time = 60 - (now - oldest)
            raise RuntimeError(f"Rate limit exceeded. Try again in {wait_time:.0f}s")

    headers = {"Accept": "application/vnd.github.v3+json"}
    if GITHUB_TOKEN:
        headers["Authorization"] = f"token {GITHUB_TOKEN}"

    response = httpx.get(url, headers=headers, params=params, timeout=10.0)
    response.raise_for_status()

    _request_times.append(time.time())
    return response.json()


@mcp.tool()
def get_repository_info(owner: str, repo: str) -> str:
    """
    Get metadata for a GitHub repository: stars, forks, open issues, language, etc.
    """
    data = rate_limited_get(f"{BASE_URL}/repos/{owner}/{repo}")
    # Return only the fields useful for context (avoid token bloat)
    filtered = {
        "full_name": data.get("full_name"),
        "description": data.get("description"),
        "stars": data.get("stargazers_count"),
        "forks": data.get("forks_count"),
        "open_issues": data.get("open_issues_count"),
        "language": data.get("language"),
        "topics": data.get("topics", []),
        "updated_at": data.get("updated_at"),
    }
    return json.dumps(filtered, indent=2)


@mcp.tool()
def list_open_issues(
    owner: str,
    repo: str,
    label: Optional[str] = None,
    limit: int = 20
) -> str:
    """
    List open issues for a repository, optionally filtered by label.
    """
    params = {"state": "open", "per_page": min(limit, 100)}
    if label:
        params["labels"] = label

    issues = rate_limited_get(f"{BASE_URL}/repos/{owner}/{repo}/issues", params)

    # Normalize to essential fields
    normalized = [
        {
            "number": issue["number"],
            "title": issue["title"],
            "labels": [l["name"] for l in issue.get("labels", [])],
            "created_at": issue["created_at"],
            "comments": issue["comments"],
            "url": issue["html_url"]
        }
        for issue in issues[:limit]
        if "pull_request" not in issue  # Exclude PRs
    ]

    return json.dumps({"issues": normalized, "count": len(normalized)}, indent=2)


if __name__ == "__main__":
    mcp.run()
```

---

## Testing MCP Servers

Good tests for MCP servers cover three things: tool correctness, resource accessibility, and error handling.

```python
# test_server.py
"""
Test suite for our analytics MCP server.
Uses pytest with asyncio support.
"""

import asyncio
import json
import pytest
import pytest_asyncio
from pathlib import Path

# We test the server functions directly (unit tests)
# and via the MCP protocol (integration tests)

# ─────────────────────────────────────────────
# UNIT TESTS: Test tool functions directly
# ─────────────────────────────────────────────

from server import query_database, list_tables, get_table_schema, setup_demo_db, DB_PATH


@pytest.fixture(autouse=True)
def setup_database(tmp_path, monkeypatch):
    """Create a fresh test database for each test."""
    test_db = tmp_path / "test_analytics.db"
    monkeypatch.setattr("server.DB_PATH", test_db)
    setup_demo_db()
    yield test_db


class TestQueryDatabase:
    def test_basic_select(self):
        result = json.loads(query_database("SELECT * FROM users"))
        assert result["count"] == 3
        assert "rows" in result
        assert len(result["rows"]) == 3

    def test_filtered_select(self):
        result = json.loads(query_database("SELECT * FROM users WHERE plan = 'pro'"))
        assert result["count"] == 1
        assert result["rows"][0]["plan"] == "pro"

    def test_limit_injection(self):
        """Verify LIMIT is injected when not present."""
        result = json.loads(query_database("SELECT * FROM events", limit=2))
        assert result["count"] <= 2

    def test_blocks_insert(self):
        with pytest.raises(ValueError, match="Only SELECT queries"):
            query_database("INSERT INTO users VALUES ('bad', 'x@x.com', 'free', '2024-01-01')")

    def test_blocks_drop(self):
        with pytest.raises(ValueError, match="Only SELECT queries"):
            query_database("DROP TABLE users")

    def test_invalid_sql_raises_runtime_error(self):
        with pytest.raises(RuntimeError, match="Query failed"):
            query_database("SELECT * FROM nonexistent_table_xyz")

    def test_columns_in_response(self):
        result = json.loads(query_database("SELECT id, email FROM users LIMIT 1"))
        assert "columns" in result
        assert "id" in result["columns"]
        assert "email" in result["columns"]


class TestListTables:
    def test_returns_expected_tables(self):
        result = json.loads(list_tables())
        table_names = [t["name"] for t in result]
        assert "users" in table_names
        assert "events" in table_names

    def test_returns_type_field(self):
        result = json.loads(list_tables())
        for table in result:
            assert "type" in table
            assert table["type"] in ("table", "view")


class TestGetTableSchema:
    def test_users_schema(self):
        result = json.loads(get_table_schema("users"))
        column_names = [col["name"] for col in result]
        assert "id" in column_names
        assert "email" in column_names
        assert "plan" in column_names

    def test_nonexistent_table_raises(self):
        with pytest.raises(ValueError, match="not found"):
            get_table_schema("ghost_table")


# ─────────────────────────────────────────────
# INTEGRATION TESTS: Test via MCP protocol
# ─────────────────────────────────────────────

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


@pytest.mark.asyncio
async def test_mcp_tool_discovery():
    """Verify the server advertises all expected tools."""
    server_params = StdioServerParameters(command="python", args=["server.py"])

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools_response = await session.list_tools()
            tool_names = [t.name for t in tools_response.tools]

            assert "query_database" in tool_names
            assert "list_tables" in tool_names
            assert "get_table_schema" in tool_names
            assert "get_row_counts" in tool_names


@pytest.mark.asyncio
async def test_mcp_resource_read():
    """Verify schema resource returns valid SQL."""
    server_params = StdioServerParameters(command="python", args=["server.py"])

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.read_resource("database://schema")

            # Schema should contain CREATE TABLE statements
            content = result.contents[0].text
            assert "CREATE TABLE" in content
            assert "users" in content
            assert "events" in content


@pytest.mark.asyncio
async def test_mcp_tool_call_via_protocol():
    """Test calling a tool through the full MCP protocol stack."""
    server_params = StdioServerParameters(command="python", args=["server.py"])

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool("list_tables", {})

            assert result.content
            response_text = result.content[0].text
            data = json.loads(response_text)
            assert isinstance(data, list)
            assert len(data) >= 2
```

Run the tests:

```bash
# Install test dependencies
pip install pytest pytest-asyncio

# Run all tests
pytest test_server.py -v

# Run only unit tests (fast, no subprocess)
pytest test_server.py -v -k "not mcp_"

# Run only integration tests
pytest test_server.py -v -k "mcp_"
```

---

## Key Takeaways

- **MCP solves the N×M integration problem.** Instead of every app building custom integrations for every tool, MCP provides one standard protocol. Any MCP-compatible client works with any MCP-compatible server.

- **The three primitives cover everything.** Tools (do things), Resources (read things), Prompts (template things). Most context engineering needs map cleanly onto one of these.

- **Context injection happens at two levels.** Pre-injection via resources (load schema before first call), and dynamic injection via tool results (inject data as the model asks for it). Understanding which to use is a key context engineering skill.

- **FastMCP makes server authoring fast.** Python decorators handle schema generation, type coercion, and protocol serialization. Focus on your business logic, not the protocol.

- **Test MCP servers at two levels.** Unit tests on the tool functions themselves (fast, isolated), and integration tests via the MCP protocol (slower, but validates the full stack).

- **Context routing with MCP is powerful.** Use different models for different query complexities, and constrain which tools each model can access based on the route. This controls both cost and capability.

- **Security is your responsibility.** MCP doesn't restrict what tools can do. Block destructive SQL, use path allowlists for filesystem access, and implement rate limiting for external APIs — the protocol won't do this for you.

---

## Exercises

**Exercise 1 — Extend the Analytics Server**
Add a tool called `export_csv` that runs a query and returns results as CSV text. Add a resource `database://recent-events` that returns the last 100 events. Test both with the unit test patterns shown above.

**Exercise 2 — Build a Weather MCP Server**
Create an MCP server that wraps a free weather API (try Open-Meteo, which requires no API key). Expose a `get_current_weather(latitude, longitude)` tool and a `get_forecast(latitude, longitude, days)` tool. Add a prompt called `weather_briefing` that takes a location name and generates a formatted daily briefing.

**Exercise 3 — Context Routing Enhancement**
Extend the `routed_query` function to use an LLM classifier instead of heuristics. Make a fast call to `claude-haiku-4-5` with the user's question and ask it to classify complexity as "simple", "moderate", or "complex". Measure whether this improves routing accuracy on a test set of 20 questions.

**Exercise 4 — Multi-Server Client**
Modify the client to connect to both the analytics server and the filesystem server simultaneously. Add logic so the model can decide which server to query based on the question type. Test with questions like "What's in the src/ directory?" and "How many users signed up last month?"

**Exercise 5 — Production Hardening**
Add to the analytics server: (1) query execution time logging, (2) a maximum query complexity limit (reject queries with more than 5 JOINs), and (3) result size limiting that truncates output to stay under a configurable token budget. Verify all three with tests.
