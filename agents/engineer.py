"""
agents/engineer.py

Feature Engineer agent for GenesisOS. Implements an approved Architecture
Spec into a unified diff via qwen3.6-flash (DashScope) or claude-haiku-4-5
(Anthropic backup, selected via LLM_PROVIDER), pushes the change via the
GitHub MCP client, and opens a PR.

Pydantic models (ArchitectureSpec, PullRequest, QAFinding, etc.) are defined
in run_swarm.py and imported from there, per project convention.
"""

import os
import re
import json
import uuid
from datetime import datetime, timezone
from typing import Optional, List

from run_swarm import ArchitectureSpec, PullRequest, QAFinding
from mcp import github_mcp_client
from agents.llm_client import call_llm

PROMPT_PATH = os.path.join("agents", "prompts", "engineer.txt")
RUN_LOG_PATH = os.path.join("state", "run_log.jsonl")

GITHUB_REPO = os.getenv("GITHUB_REPO", "")
BASE_BRANCH = os.getenv("GITHUB_BASE_BRANCH", "main")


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


def _build_user_message(spec: dict, qa_findings: Optional[List[dict]]) -> str:
    if not qa_findings:
        return f"Architecture Spec:\n{json.dumps(spec, indent=2)}"

    findings_lines = []
    for finding in qa_findings:
        findings_lines.append(
            f"- file: {finding['file']}, line: {finding['line']}, "
            f"severity: {finding['severity']}, category: {finding.get('category', '')}, "
            f"description: {finding.get('description', '')}"
        )
    findings_block = "\n".join(findings_lines)

    return (
        f"Architecture Spec:\n{json.dumps(spec, indent=2)}\n\n"
        f"QA BLOCKED this submission. Address each finding at its specific "
        f"file and line number. Do not perform a generic rewrite.\n\n"
        f"Findings:\n{findings_block}"
    )


def _call_engineer_llm(user_message: str, system_prompt: str) -> str:
    """
    Calls the active LLM provider (DashScope's qwen3.6-flash by default, or
    Anthropic's claude-haiku-4-5 when LLM_PROVIDER=anthropic) via the
    provider-agnostic shim in agents/llm_client.py.
    """
    return call_llm(system_prompt=system_prompt, user_message=user_message, task="engineer")


def _parse_engineer_response(raw_response: str) -> tuple:
    """
    Splits the raw response into (diff, commit_message) per the Engineer's
    output contract: unified diff, then a line starting with 'COMMIT MESSAGE:'.
    """
    marker = "COMMIT MESSAGE:"
    if marker not in raw_response:
        raise ValueError("Engineer response missing 'COMMIT MESSAGE:' marker")

    marker_index = raw_response.index(marker)
    diff = raw_response[:marker_index].strip()
    commit_message = raw_response[marker_index + len(marker):].strip()

    if not diff:
        raise ValueError("Engineer response contained an empty diff")
    if not commit_message:
        raise ValueError("Engineer response contained an empty commit message")

    return diff, commit_message


def _extract_files_changed(diff: str) -> List[str]:
    """Extracts file paths from unified diff '+++ b/path' headers."""
    files = []
    for line in diff.splitlines():
        match = re.match(r"^\+\+\+ b/(.+)$", line)
        if match:
            files.append(match.group(1))
    return files


def _parse_diff_to_files(diff: str) -> dict:
    """
    Reconstructs full file contents from a unified diff's added lines,
    keyed by file path. This is a minimal reconstruction assuming new/whole
    file content is expressed via '+' lines, suitable for commit_files().
    """
    files = {}
    current_file = None
    current_lines = []

    for line in diff.splitlines():
        header_match = re.match(r"^\+\+\+ b/(.+)$", line)
        if header_match:
            if current_file is not None:
                files[current_file] = "\n".join(current_lines)
            current_file = header_match.group(1)
            current_lines = []
            continue

        if current_file is not None and line.startswith("+") and not line.startswith("+++"):
            current_lines.append(line[1:])

    if current_file is not None:
        files[current_file] = "\n".join(current_lines)

    return files


def run_engineer(
    spec: dict,
    qa_finding: Optional[dict] = None,
) -> PullRequest:
    """
    Runs the Feature Engineer agent: implements the spec (or addresses QA
    findings on resubmission) via qwen3.6-flash, pushes via GitHub MCP client,
    and opens a PR. Returns the resulting PullRequest.

    qa_finding: when provided (resubmission path), expected to be a dict with
    a 'findings' key containing a list of QAFinding-shaped dicts.
    """
    system_prompt = _load_system_prompt()
    is_resubmission = qa_finding is not None
    qa_findings_list = qa_finding.get("findings") if is_resubmission else None

    user_message = _build_user_message(spec, qa_findings_list)
    raw_response = _call_engineer_llm(user_message, system_prompt)
    diff, commit_message = _parse_engineer_response(raw_response)

    files_changed = _extract_files_changed(diff)
    files_content = _parse_diff_to_files(diff)

    pr_id = str(uuid.uuid4())
    branch_name = f"genesisos/{spec['spec_id']}/{pr_id[:8]}"

    github_mcp_client.create_branch(GITHUB_REPO, branch_name, BASE_BRANCH)
    github_mcp_client.commit_files(GITHUB_REPO, branch_name, files_content, commit_message)
    pr_url = github_mcp_client.open_pr(
        GITHUB_REPO,
        branch_name,
        title=commit_message.splitlines()[0],
        body=f"Spec: {spec['spec_id']} (v{spec['version']})\n\n{commit_message}",
    )

    pull_request = PullRequest(
        pr_id=pr_id,
        spec_id=spec["spec_id"],
        diff=diff,
        files_changed=files_changed,
        commit_message=commit_message,
    )

    event_payload = {
        "pr_id": pr_id,
        "spec_id": spec["spec_id"],
        "branch": branch_name,
        "pr_url": pr_url,
        "files_changed": files_changed,
    }

    if is_resubmission:
        _log_event("pr_resubmitted", event_payload)
    else:
        _log_event("pr_opened", event_payload)

    return pull_request