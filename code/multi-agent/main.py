"""
Multi-Agent Code Reviewer
=========================
An orchestrator agent fans out a code review task to three specialist agents
(security, performance, style), each with isolated context. Results are merged
into a unified report using the fan-out / fan-in pattern.

Requirements:
    pip install httpx

Usage:
    python main.py
    # OPENAI_BASE_URL / OPENAI_API_KEY / OPENAI_MODEL are read from env.
"""

import concurrent.futures
import json
import os
import re
import textwrap
from dataclasses import dataclass
from typing import Optional

import httpx

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

BASE_URL = os.getenv("OPENAI_BASE_URL", "http://localhost:11434/v1")
API_KEY = os.getenv("OPENAI_API_KEY", "ollama")
MODEL = os.getenv("OPENAI_MODEL", "llama3.2")


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------

@dataclass
class Finding:
    domain: str             # "security" | "performance" | "style"
    severity: str           # "critical" | "high" | "medium" | "low" | "info"
    title: str
    description: str
    line_reference: Optional[str] = None   # e.g. "line 12" or "lines 20-25"


@dataclass
class SpecialistResult:
    domain: str
    findings: list[Finding]
    raw_response: str


# ---------------------------------------------------------------------------
# Specialist System Prompts
# ---------------------------------------------------------------------------

# Each specialist has a narrow, domain-specific system prompt.
# Crucially, specialists never see each other's prompts or outputs.

SECURITY_PROMPT = textwrap.dedent("""\
    You are a security code reviewer. Your job is to identify security
    vulnerabilities in the code provided. Focus on:
    - Injection vulnerabilities (SQL, command, XSS)
    - Authentication and authorization flaws
    - Sensitive data exposure (hardcoded secrets, logging of PII)
    - Insecure deserialization
    - Use of dangerous built-ins (eval, exec, pickle with untrusted input)

    Respond with a JSON array of findings. Each finding must have:
    {
      "severity": "critical" | "high" | "medium" | "low" | "info",
      "title": "short title",
      "description": "explanation of the issue and how to fix it",
      "line_reference": "line N" or null
    }

    If there are no security issues, return an empty array: []
    Return ONLY the JSON array, no prose before or after.
""")

PERFORMANCE_PROMPT = textwrap.dedent("""\
    You are a performance code reviewer. Your job is to identify performance
    problems in the code provided. Focus on:
    - Algorithmic complexity (nested loops on large inputs, O(n²) or worse)
    - Unnecessary memory allocations inside loops
    - Redundant computations (recalculating the same value repeatedly)
    - Missing early-exit conditions
    - Inefficient data structure choices

    Respond with a JSON array of findings. Each finding must have:
    {
      "severity": "high" | "medium" | "low" | "info",
      "title": "short title",
      "description": "explanation of the issue and suggested improvement",
      "line_reference": "line N" or null
    }

    If there are no performance issues, return an empty array: []
    Return ONLY the JSON array, no prose before or after.
""")

STYLE_PROMPT = textwrap.dedent("""\
    You are a code style and readability reviewer. Your job is to identify
    style and documentation issues in the code provided. Focus on:
    - Missing or inadequate docstrings / comments
    - Unclear variable and function names
    - Functions that are too long or do too many things
    - Violation of the single-responsibility principle
    - Dead code or unused variables
    - Inconsistent formatting

    Respond with a JSON array of findings. Each finding must have:
    {
      "severity": "medium" | "low" | "info",
      "title": "short title",
      "description": "explanation of the issue and how to improve it",
      "line_reference": "line N" or null
    }

    If there are no style issues, return an empty array: []
    Return ONLY the JSON array, no prose before or after.
""")

ORCHESTRATOR_MERGE_PROMPT = textwrap.dedent("""\
    You are a senior code review coordinator. You have received findings from
    three specialist reviewers (security, performance, style). Your job is to:

    1. Deduplicate: if multiple specialists flagged the same issue, merge them
       into one finding and note which domains agreed.
    2. Prioritize: sort all findings by severity (critical → high → medium → low → info).
    3. Produce a concise executive summary (2-3 sentences) at the top.

    Return a JSON object with this structure:
    {
      "summary": "2-3 sentence executive summary",
      "findings": [
        {
          "severity": "...",
          "domains": ["security", "performance"],
          "title": "...",
          "description": "...",
          "line_reference": "..." or null
        }
      ]
    }

    Return ONLY the JSON object, no prose before or after.
""")


# ---------------------------------------------------------------------------
# LLM Helper
# ---------------------------------------------------------------------------

def call_llm(client: httpx.Client, system: str, user: str,
             max_tokens: int = 1024) -> str:
    """Send a single-turn chat request and return the response text."""
    resp = client.post(
        "/chat/completions",
        json={
            "model": MODEL,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "max_tokens": max_tokens,
        },
        timeout=90,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


def parse_json_response(text: str) -> Any:
    """Extract and parse the first JSON structure from a model response."""
    # Try direct parse first
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # Try to extract from a fenced code block
    match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass
    # Try to find the first complete JSON structure
    match = re.search(r"(\[[\s\S]*\]|\{[\s\S]*\})", text)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass
    return None


# ---------------------------------------------------------------------------
# Specialist Agents (isolated context)
# ---------------------------------------------------------------------------

def run_specialist(domain: str, system_prompt: str, code: str,
                   client: httpx.Client) -> SpecialistResult:
    """
    Run a single specialist agent on the provided code.

    Each specialist gets its own system_prompt and sees only the code
    under review — no cross-contamination from other specialists.
    """
    print(f"[{domain}] Starting review...")

    user_message = f"Review this code:\n\n```python\n{code}\n```"
    raw = call_llm(client, system=system_prompt, user=user_message)

    # Parse findings
    parsed = parse_json_response(raw)
    findings: list[Finding] = []

    if isinstance(parsed, list):
        for item in parsed:
            if not isinstance(item, dict):
                continue
            findings.append(Finding(
                domain=domain,
                severity=item.get("severity", "info"),
                title=item.get("title", "Unnamed issue"),
                description=item.get("description", ""),
                line_reference=item.get("line_reference"),
            ))

    print(f"[{domain}] Found {len(findings)} issue(s).")
    return SpecialistResult(domain=domain, findings=findings, raw_response=raw)


# ---------------------------------------------------------------------------
# Orchestrator: Fan-Out and Fan-In
# ---------------------------------------------------------------------------

def fan_out(code: str, client: httpx.Client) -> list[SpecialistResult]:
    """
    Dispatch all three specialist agents in parallel using a thread pool.
    Returns results in the order: security, performance, style.
    """
    specialists = [
        ("security", SECURITY_PROMPT),
        ("performance", PERFORMANCE_PROMPT),
        ("style", STYLE_PROMPT),
    ]

    results: list[SpecialistResult] = []

    # Run specialists in parallel — each has its own isolated context
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        futures = {
            executor.submit(run_specialist, domain, prompt, code, client): domain
            for domain, prompt in specialists
        }
        for future in concurrent.futures.as_completed(futures):
            domain = futures[future]
            try:
                results.append(future.result())
            except Exception as exc:
                print(f"[{domain}] Error: {exc}")
                results.append(SpecialistResult(domain=domain, findings=[], raw_response=str(exc)))

    return results


def fan_in(results: list[SpecialistResult], client: httpx.Client) -> dict:
    """
    Merge specialist results using the orchestrator LLM.

    The orchestrator receives all findings serialized to JSON and is
    instructed to deduplicate and prioritize them.
    """
    # Serialize all findings for the orchestrator
    all_findings_data = []
    for result in results:
        for f in result.findings:
            all_findings_data.append({
                "domain": f.domain,
                "severity": f.severity,
                "title": f.title,
                "description": f.description,
                "line_reference": f.line_reference,
            })

    user_message = (
        f"Here are the raw findings from the three specialist reviewers:\n\n"
        f"```json\n{json.dumps(all_findings_data, indent=2)}\n```\n\n"
        "Produce the merged, deduplicated, prioritized report."
    )

    print("\n[orchestrator] Merging findings...")
    raw = call_llm(client, system=ORCHESTRATOR_MERGE_PROMPT, user=user_message, max_tokens=2048)
    parsed = parse_json_response(raw)

    if parsed is None:
        # Fallback: return raw findings without LLM merge
        return {"summary": "Merge failed; raw findings below.", "findings": all_findings_data}

    return parsed


def format_report(merged: dict) -> str:
    """Pretty-print the merged code review report."""
    lines = []
    lines.append("=" * 60)
    lines.append("CODE REVIEW REPORT")
    lines.append("=" * 60)

    summary = merged.get("summary", "No summary available.")
    lines.append(f"\nSummary:\n{summary}\n")

    findings = merged.get("findings", [])
    if not findings:
        lines.append("No issues found.")
    else:
        lines.append(f"Findings ({len(findings)} total):\n")
        severity_order = {"critical": 0, "high": 1, "medium": 2, "low": 3, "info": 4}
        sorted_findings = sorted(
            findings,
            key=lambda f: severity_order.get(f.get("severity", "info"), 4),
        )
        for i, finding in enumerate(sorted_findings, 1):
            severity = finding.get("severity", "info").upper()
            domains = ", ".join(finding.get("domains", [finding.get("domain", "?")]))
            title = finding.get("title", "")
            line_ref = finding.get("line_reference", "")
            desc = finding.get("description", "")
            ref_str = f" ({line_ref})" if line_ref else ""
            lines.append(f"  [{i}] [{severity}] [{domains}] {title}{ref_str}")
            lines.append(f"      {desc}\n")

    lines.append("=" * 60)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Demo Code to Review
# ---------------------------------------------------------------------------

SAMPLE_CODE = textwrap.dedent("""\
    import pickle
    import sqlite3

    SECRET_KEY = "hardcoded_secret_123"

    def get_user(conn, username):
        query = "SELECT * FROM users WHERE username = '" + username + "'"
        cursor = conn.execute(query)
        return cursor.fetchone()

    def find_duplicates(items):
        duplicates = []
        for i in range(len(items)):
            for j in range(len(items)):
                if i != j and items[i] == items[j]:
                    if items[i] not in duplicates:
                        duplicates.append(items[i])
        return duplicates

    def load_config(data):
        return pickle.loads(data)

    def process(x):
        r = []
        for i in x:
            r.append(i * 2)
        return r
""")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("Multi-Agent Code Reviewer")
    print(f"Model: {MODEL}  Endpoint: {BASE_URL}\n")

    client = httpx.Client(
        base_url=BASE_URL,
        headers={"Authorization": f"Bearer {API_KEY}"},
    )

    print("Code under review:")
    print("-" * 40)
    print(SAMPLE_CODE)
    print("-" * 40)

    # Fan-out: run specialists in parallel with isolated contexts
    specialist_results = fan_out(SAMPLE_CODE, client)

    # Summary of raw specialist output
    print("\n--- Specialist raw finding counts ---")
    for r in specialist_results:
        print(f"  {r.domain}: {len(r.findings)} findings")

    # Fan-in: orchestrator merges and deduplicates
    merged_report = fan_in(specialist_results, client)

    # Format and display
    report_text = format_report(merged_report)
    print(report_text)


if __name__ == "__main__":
    main()
