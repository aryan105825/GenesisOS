"""
agents/qa_agent.py

Security/QA agent for GenesisOS. Runs ruff as a subprocess against the
changed files in a PullRequest (this is a local subprocess linter wrapper,
NOT an MCP client -- ruff has no MCP server in this project), captures a
Playwright screenshot of the staged build via the Playwright MCP client, and
sends that screenshot to qwen3-omni (DashScope) or claude-sonnet-5
(Anthropic backup, selected via LLM_PROVIDER) for visual defect analysis.

Pydantic models (PullRequest, QAFinding, ArchitectureSpec, etc.) are defined
in run_swarm.py and imported from there, per project convention.
"""

import os
import json
import subprocess
from datetime import datetime, timezone
from typing import List

from run_swarm import PullRequest, QAFinding
from mcp import playwright_mcp_client
from agents.llm_client import call_llm, strip_json_fences, image_file_to_base64

PROMPT_PATH = os.path.join("agents", "prompts", "qa_agent.txt")
RUN_LOG_PATH = os.path.join("state", "run_log.jsonl")
SCREENSHOT_DIR = os.path.join("state", "screenshots")

STAGED_BUILD_URL = os.getenv("STAGED_BUILD_URL", "http://localhost:8000")

# Ruff rule-code-prefix -> severity mapping.
# E/F 1xx -> low, 2xx -> medium, 3xx-4xx -> high, 5xx+ -> critical.
RUFF_SEVERITY_MAP = {
    "1": "low",
    "2": "medium",
    "3": "high",
    "4": "high",
    "5": "critical",
}


def _load_system_prompt() -> str:
    with open(PROMPT_PATH, "r", encoding="utf-8") as f:
        return f.read()


def _log_event(event_type: str, payload: dict) -> None:
    os.makedirs(os.path.dirname(RUN_LOG_PATH), exist_ok=True)
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event": event_type,
        **payload,
    }
    with open(RUN_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def _severity_for_ruff_code(code: str) -> str:
    """
    Maps a ruff rule code (e.g. 'E501', 'F401') to a severity level using the
    numeric-prefix mapping: 1xx=low, 2xx=medium, 3xx-4xx=high, 5xx+=critical.
    Falls back to 'low' for codes that don't carry a recognizable numeric prefix.
    """
    digits = "".join(ch for ch in code if ch.isdigit())
    if not digits:
        return "low"
    first_digit = digits[0]
    return RUFF_SEVERITY_MAP.get(first_digit, "low")


def _run_ruff(files_changed: List[str]) -> List[dict]:
    """
    Runs ruff as a local subprocess (NOT an MCP call) against the changed
    files and parses its JSON output into structured lint findings.
    """
    if not files_changed:
        return []

    existing_files = [f for f in files_changed if os.path.exists(f)]
    if not existing_files:
        return []

    try:
        result = subprocess.run(
            ["ruff", "check", "--output-format=json", *existing_files],
            capture_output=True,
            text=True,
            timeout=120,
        )
    except FileNotFoundError:
        raise RuntimeError("ruff is not installed or not on PATH")
    except subprocess.TimeoutExpired:
        raise RuntimeError("ruff subprocess timed out after 120s")

    # ruff exits non-zero when it finds lint violations; that is expected.
    stdout = result.stdout.strip()
    if not stdout:
        return []

    try:
        ruff_output = json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"failed to parse ruff JSON output: {exc}")

    findings = []
    for item in ruff_output:
        code = item.get("code") or ""
        findings.append(
            {
                "file": item.get("filename", "unknown"),
                "line": item.get("location", {}).get("row", 0),
                "severity": _severity_for_ruff_code(code),
                "category": "style" if code.startswith("E") else "correctness",
                "description": f"[{code}] {item.get('message', 'no message provided')}",
            }
        )
    return findings


def _call_visual_analysis_llm(screenshot_path: str, system_prompt: str) -> List[dict]:
    """
    Sends the screenshot to the active provider's vision model -- qwen3-omni
    via DashScope by default, or claude-sonnet-5 via Anthropic when
    LLM_PROVIDER=anthropic -- for visual defect analysis. Expects a JSON
    array of finding objects in the response text.
    """
    encoded_image = image_file_to_base64(screenshot_path)

    user_message = (
        "Analyze this screenshot for visual defects: broken layout, "
        "overlapping or clipped elements, missing content, unstyled or "
        "broken components, and rendering failures. Return ONLY a JSON "
        "array of finding objects, each with: file (use the screenshot "
        "path as a stand-in), line (use 0), severity, category "
        "('visual'), description."
    )

    raw_response = call_llm(
        system_prompt=system_prompt,
        user_message=user_message,
        task="qa_agent_vision",
        image_base64=encoded_image,
        image_media_type="image/png",
    )

    try:
        visual_findings = json.loads(strip_json_fences(raw_response))
    except json.JSONDecodeError as exc:
        raise ValueError(f"visual analysis response was not valid JSON: {exc}")

    return visual_findings


def run_qa_agent(pull_request: dict) -> QAFinding:
    """
    Runs the Security/QA agent: lints changed files with ruff, captures a
    Playwright screenshot of the staged build, sends it to qwen3-omni for
    visual defect analysis, and combines everything into a QAFinding.
    Sets blocked=True if any critical or high severity finding exists
    (lint or visual).
    """
    system_prompt = _load_system_prompt()
    files_changed = pull_request.get("files_changed", [])

    lint_findings = _run_ruff(files_changed)

    visual_findings: List[dict] = []
    screenshot_available = playwright_mcp_client.health_check()
    if screenshot_available:
        os.makedirs(SCREENSHOT_DIR, exist_ok=True)
        screenshot_path = os.path.join(
            SCREENSHOT_DIR, f"{pull_request['pr_id']}.png"
        )
        try:
            playwright_mcp_client.screenshot(STAGED_BUILD_URL, screenshot_path)
            visual_findings = _call_visual_analysis_llm(screenshot_path, system_prompt)
        except Exception as exc:
            visual_findings = [
                {
                    "file": screenshot_path,
                    "line": 0,
                    "severity": "medium",
                    "category": "visual",
                    "description": f"visual analysis could not be completed: {exc}",
                }
            ]

    all_findings = lint_findings + visual_findings

    blocked = any(f.get("severity") in ("critical", "high") for f in all_findings)

    critical_count = sum(1 for f in all_findings if f.get("severity") == "critical")
    high_count = sum(1 for f in all_findings if f.get("severity") == "high")
    summary = (
        f"{len(all_findings)} finding(s): {critical_count} critical, {high_count} high. "
        f"{'Blocked' if blocked else 'Not blocked'}."
    )

    qa_finding = QAFinding(
        pr_id=pull_request["pr_id"],
        spec_id=pull_request["spec_id"],
        blocked=blocked,
        findings=all_findings,
        summary=summary,
    )

    _log_event(
        "qa_finding",
        {
            "pr_id": pull_request["pr_id"],
            "spec_id": pull_request["spec_id"],
            "blocked": blocked,
            "finding_count": len(all_findings),
        },
    )

    return qa_finding