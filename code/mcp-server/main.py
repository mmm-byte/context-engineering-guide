"""
MCP-Powered Personal Assistant — MCP Server
=============================================
A Model Context Protocol server that exposes calendar, email, and notes
integrations as typed tools and resources. Ships with realistic stub data
so the demo runs without any external accounts.

Replace the stub data sections (marked with "# STUB") with real API calls
to connect to Google Calendar, Gmail, or a notes service.

Requirements:
    pip install fastmcp httpx

Usage:
    # Run server in stdio mode (default for Claude Desktop / MCP clients):
    python main.py

    # The server can also be tested directly:
    python main.py --test

Protocol reference: https://modelcontextprotocol.io
"""

import argparse
import json
from datetime import datetime, timedelta
from typing import Any

try:
    from fastmcp import FastMCP
    HAS_FASTMCP = True
except ImportError:
    HAS_FASTMCP = False
    print("[warning] fastmcp not installed. Install with: pip install fastmcp")
    print("[warning] Running in demo mode (tool functions only, no MCP server).\n")


# ---------------------------------------------------------------------------
# Stub Data (replace with real API calls for production)
# ---------------------------------------------------------------------------

TODAY = datetime.now().date().isoformat()
TOMORROW = (datetime.now() + timedelta(days=1)).date().isoformat()

STUB_CALENDAR: list[dict[str, Any]] = [
    {
        "id": "evt_001",
        "title": "Team standup",
        "date": TODAY,
        "start_time": "09:00",
        "end_time": "09:15",
        "attendees": ["alice@example.com", "bob@example.com"],
        "description": "Daily sync — review blockers and priorities.",
    },
    {
        "id": "evt_002",
        "title": "Design review: context dashboard",
        "date": TODAY,
        "start_time": "14:00",
        "end_time": "15:00",
        "attendees": ["carol@example.com"],
        "description": "Review wireframes for the new token usage dashboard.",
    },
    {
        "id": "evt_003",
        "title": "1:1 with manager",
        "date": TOMORROW,
        "start_time": "10:00",
        "end_time": "10:30",
        "attendees": ["david@example.com"],
        "description": "Weekly 1:1. Topics: project status, next quarter goals.",
    },
]

STUB_EMAILS: list[dict[str, Any]] = [
    {
        "id": "msg_001",
        "from": "carol@example.com",
        "subject": "Wireframes ready for review",
        "date": TODAY,
        "read": False,
        "preview": "Hi, I've uploaded the wireframes to the shared drive. Please review before our 2pm meeting.",
    },
    {
        "id": "msg_002",
        "from": "noreply@github.com",
        "subject": "PR review requested: context-engineering-guide #42",
        "date": TODAY,
        "read": False,
        "preview": "Bob requested your review on PR #42: Add chapter 09.",
    },
    {
        "id": "msg_003",
        "from": "david@example.com",
        "subject": "Topics for tomorrow's 1:1",
        "date": TODAY,
        "read": True,
        "preview": "Please add anything you'd like to discuss to our shared agenda doc.",
    },
]

STUB_NOTES: list[dict[str, Any]] = [
    {
        "id": "note_001",
        "title": "Context engineering reading list",
        "updated": TODAY,
        "tags": ["research", "ai"],
        "content": (
            "Books and papers to read:\n"
            "- Attention is All You Need (Vaswani et al.)\n"
            "- RAG paper (Lewis et al., 2020)\n"
            "- ReAct paper (Yao et al., 2022)\n"
            "TODO: summarize each after reading"
        ),
    },
    {
        "id": "note_002",
        "title": "Project ideas",
        "updated": TODAY,
        "tags": ["ideas"],
        "content": (
            "Ideas backlog:\n"
            "- Build a token budget visualizer\n"
            "- Write a blog post on context window management\n"
            "TODO: pick one to start next sprint"
        ),
    },
    {
        "id": "note_003",
        "title": "Meeting notes: architecture review",
        "updated": TOMORROW,
        "tags": ["meeting", "architecture"],
        "content": "Decisions: use ChromaDB for local dev, Qdrant for prod. Next step: spike on Qdrant.",
    },
]


# ---------------------------------------------------------------------------
# Tool Implementations
# ---------------------------------------------------------------------------

def get_calendar_events(date: str | None = None,
                         days_ahead: int = 1) -> list[dict[str, Any]]:
    """
    Return calendar events for a date range.

    Args:
        date:       ISO date string (YYYY-MM-DD). Defaults to today.
        days_ahead: How many days ahead to include (default 1 = today only).

    Returns:
        List of event dicts sorted by date and start_time.
    """
    if date is None:
        date = TODAY

    start = datetime.fromisoformat(date).date()
    end = start + timedelta(days=days_ahead - 1)

    events = [
        e for e in STUB_CALENDAR
        if start <= datetime.fromisoformat(e["date"]).date() <= end
    ]
    return sorted(events, key=lambda e: (e["date"], e["start_time"]))


def create_calendar_event(title: str, date: str, start_time: str,
                           end_time: str, description: str = "",
                           attendees: list[str] | None = None) -> dict[str, Any]:
    """
    Create a new calendar event.

    Args:
        title:       Event title.
        date:        ISO date string (YYYY-MM-DD).
        start_time:  Start time as HH:MM.
        end_time:    End time as HH:MM.
        description: Optional event description.
        attendees:   List of attendee email addresses.

    Returns:
        The created event dict.
    """
    import uuid
    new_event = {
        "id": f"evt_{uuid.uuid4().hex[:6]}",
        "title": title,
        "date": date,
        "start_time": start_time,
        "end_time": end_time,
        "description": description,
        "attendees": attendees or [],
    }
    # STUB: in production, call Google Calendar API here
    STUB_CALENDAR.append(new_event)
    return new_event


def get_emails(unread_only: bool = True,
               max_results: int = 10) -> list[dict[str, Any]]:
    """
    Return recent emails, optionally filtered to unread only.

    Args:
        unread_only:  If True (default), return only unread messages.
        max_results:  Maximum number of emails to return.

    Returns:
        List of email summary dicts.
    """
    emails = STUB_EMAILS
    if unread_only:
        emails = [e for e in emails if not e["read"]]
    return emails[:max_results]


def search_notes(query: str, tag: str | None = None) -> list[dict[str, Any]]:
    """
    Search notes by keyword and optional tag.

    Args:
        query: Keyword to search in note title and content.
        tag:   Optional tag to filter by.

    Returns:
        List of matching note dicts (content truncated to 300 chars).
    """
    query_lower = query.lower()
    results = []
    for note in STUB_NOTES:
        matches_query = (
            query_lower in note["title"].lower()
            or query_lower in note["content"].lower()
        )
        matches_tag = (tag is None) or (tag in note["tags"])
        if matches_query and matches_tag:
            summary = dict(note)
            summary["content"] = note["content"][:300]
            results.append(summary)
    return results


# ---------------------------------------------------------------------------
# MCP Server Definition
# ---------------------------------------------------------------------------

def build_server() -> "FastMCP":
    """
    Build and return the FastMCP server with tools and resources registered.
    """
    mcp = FastMCP(
        name="personal-assistant",
        description="A context-aware personal assistant for calendar, email, and notes.",
    )

    # ------------------------------------------------------------------
    # Tools
    # ------------------------------------------------------------------

    @mcp.tool()
    def get_events(date: str | None = None, days_ahead: int = 1) -> str:
        """
        Get calendar events for a date range.

        Use this to answer questions like "what's on my calendar today?"
        or "what do I have scheduled this week?".

        Args:
            date:       Start date as YYYY-MM-DD. Defaults to today.
            days_ahead: Number of days to include (1 = just the start date).
        """
        events = get_calendar_events(date, days_ahead)
        if not events:
            return "No events found for that period."
        return json.dumps(events, indent=2)

    @mcp.tool()
    def create_event(title: str, date: str, start_time: str,
                     end_time: str, description: str = "") -> str:
        """
        Create a new calendar event.

        Args:
            title:       Brief title for the event.
            date:        Date as YYYY-MM-DD.
            start_time:  Start time as HH:MM (24-hour).
            end_time:    End time as HH:MM (24-hour).
            description: Optional notes about the event.
        """
        event = create_calendar_event(title, date, start_time, end_time, description)
        return f"Created event: {json.dumps(event, indent=2)}"

    @mcp.tool()
    def list_emails(unread_only: bool = True) -> str:
        """
        List recent emails.

        Args:
            unread_only: If True (default), return only unread messages.
        """
        emails = get_emails(unread_only=unread_only)
        if not emails:
            return "No emails found."
        return json.dumps(emails, indent=2)

    @mcp.tool()
    def find_notes(query: str, tag: str | None = None) -> str:
        """
        Search notes by keyword and optional tag.

        Use this to look up research notes, meeting notes, or ideas.

        Args:
            query: Search term (matches title and content).
            tag:   Optional tag filter (e.g. "meeting", "ideas", "research").
        """
        notes = search_notes(query, tag)
        if not notes:
            return f"No notes found for query '{query}'."
        return json.dumps(notes, indent=2)

    # ------------------------------------------------------------------
    # Resources
    # ------------------------------------------------------------------

    @mcp.resource("calendar://today")
    def today_calendar() -> str:
        """
        Today's calendar events as a JSON resource.
        Read this resource for a quick overview of today's schedule.
        """
        events = get_calendar_events(TODAY, days_ahead=1)
        return json.dumps(events, indent=2)

    @mcp.resource("notes://recent")
    def recent_notes() -> str:
        """
        The five most recently updated notes.
        Read this resource to get a quick summary of recent activity.
        """
        sorted_notes = sorted(STUB_NOTES, key=lambda n: n["updated"], reverse=True)
        recent = sorted_notes[:5]
        return json.dumps(recent, indent=2)

    return mcp


# ---------------------------------------------------------------------------
# Demo mode (--test flag): run tool functions without the MCP protocol
# ---------------------------------------------------------------------------

def run_demo() -> None:
    """Exercise each tool function and print the results."""
    print("=" * 60)
    print("MCP Personal Assistant — Demo Mode")
    print("=" * 60)

    print("\n[tool: get_events] Today's calendar:")
    events = get_calendar_events()
    for e in events:
        print(f"  {e['start_time']}–{e['end_time']}  {e['title']}")

    print("\n[tool: get_emails] Unread emails:")
    for email in get_emails(unread_only=True):
        print(f"  From: {email['from']}")
        print(f"  Subject: {email['subject']}")
        print(f"  Preview: {email['preview'][:80]}...")

    print("\n[tool: search_notes] Notes matching 'TODO':")
    for note in search_notes("TODO"):
        print(f"  [{note['title']}] {note['content'][:120]}...")

    print("\n[tool: create_event] Creating a new event:")
    new_evt = create_calendar_event(
        title="Demo event",
        date=TODAY,
        start_time="16:00",
        end_time="16:30",
        description="Created by the MCP demo script.",
    )
    print(f"  Created: {new_evt['title']} at {new_evt['start_time']}")

    print("\n[resource: calendar://today] All events now:")
    events_after = get_calendar_events()
    for e in events_after:
        print(f"  {e['start_time']}  {e['title']}")

    print("\nDemo complete. Run without --test to start the MCP server.")


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="MCP Personal Assistant Server")
    parser.add_argument("--test", action="store_true",
                        help="Run in demo mode without starting the MCP server")
    args = parser.parse_args()

    if args.test or not HAS_FASTMCP:
        run_demo()
        return

    server = build_server()
    print("Starting MCP Personal Assistant server (stdio mode)...")
    print("Connect via Claude Desktop or any MCP-compatible client.")
    server.run()   # blocks in stdio mode


if __name__ == "__main__":
    main()
