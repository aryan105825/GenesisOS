"""
agents/architect.py

Architect agent for GenesisOS. Decomposes a one-sentence product prompt into
an Architecture Spec via qwen3.7-max (DashScope) or claude-sonnet-5
(Anthropic backup, selected via LLM_PROVIDER), then blocks on a human
approval gate before returning control to the pipeline.

Pydantic models (ArchitectureSpec, etc.) are defined in run_swarm.py and
imported from there, per project convention.
"""

import os
import json
import time
import uuid
import httpx
from datetime import datetime, timezone

from run_swarm import ArchitectureSpec
from agents.llm_client import call_llm, strip_json_fences

PROMPT_PATH = os.path.join("agents", "prompts", "architect.txt")
SPECS_DIR = os.path.join("state", "specs")
RUN_LOG_PATH = os.path.join("state", "run_log.jsonl")

REQUIRED_SPEC_KEYS = {
    "spec_id",
    "prompt",
    "stack",
    "schema",
    "ui_wireframe_description",
    "constraints",
    "status",
    "version",
}


class ArchitectRejectedError(Exception):
    def __init__(self, spec_id: str, reason: str = ""):
        self.spec_id = spec_id
        self.reason = reason
        super().__init__(f"Architecture spec '{spec_id}' was rejected. {reason}".strip())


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


def _call_architect_llm(user_prompt: str, system_prompt: str) -> str:
    """
    Calls the active LLM provider (DashScope's qwen3.7-max by default, or
    Anthropic's claude-sonnet-5 when LLM_PROVIDER=anthropic) via the
    provider-agnostic shim in agents/llm_client.py.
    """
    return call_llm(system_prompt=system_prompt, user_message=user_prompt, task="architect")


def _parse_spec(raw_response: str) -> dict:
    try:
        spec = json.loads(strip_json_fences(raw_response))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Architect LLM response was not valid JSON: {exc}")

    missing_keys = REQUIRED_SPEC_KEYS - spec.keys()
    if missing_keys:
        raise ValueError(f"Architecture Spec missing required keys: {missing_keys}")

    if not isinstance(spec.get("spec_id"), str) or not spec["spec_id"]:
        raise ValueError("Architecture Spec 'spec_id' must be a non-empty string")

    return spec


def _write_spec(spec: dict) -> str:
    os.makedirs(SPECS_DIR, exist_ok=True)
    spec_path = os.path.join(SPECS_DIR, f"{spec['spec_id']}.json")
    with open(spec_path, "w", encoding="utf-8") as f:
        json.dump(spec, f, indent=2)
    return spec_path


def _approval_gate_cli(spec: dict) -> dict:
    """
    Blocks on CLI input. User may enter:
      - APPROVE: sets status=approved, returns spec.
      - REJECT: sets status=rejected, raises ArchitectRejectedError.
      - any other string: treated as a new constraint, appended to
        spec['constraints'], and the loop re-prompts (does not re-call the LLM).
    """
    while True:
        print(json.dumps(spec, indent=2))
        print("\nEnter APPROVE, REJECT, or a constraint to add:")
        user_input = input("> ").strip()

        if user_input.upper() == "APPROVE":
            spec["status"] = "approved"
            return spec

        if user_input.upper() == "REJECT":
            spec["status"] = "rejected"
            raise ArchitectRejectedError(spec["spec_id"], reason="rejected via CLI approval gate")

        if user_input:
            spec["constraints"].append(user_input)
            print(f"\nConstraint added: {user_input}\n")


def _approval_gate_discord(spec: dict) -> dict:
    """
    Posts the spec to DISCORD_WEBHOOK_URL and polls a response file written
    by an external Discord bot/listener at state/discord_approval_response.json.
    The listener is expected to write {"decision": "APPROVE"|"REJECT"|"<constraint text>"}.
    """
    webhook_url = os.getenv("DISCORD_WEBHOOK_URL")
    if not webhook_url:
        raise ValueError("DISCORD_WEBHOOK_URL is not set but APPROVAL_GATE_MODE=discord")

    response_path = os.path.join("state", "discord_approval_response.json")
    poll_interval_seconds = 5
    max_poll_seconds = 3600
    elapsed = 0

    while True:
        message = {
            "content": (
                f"Architecture Spec `{spec['spec_id']}` (v{spec['version']}) "
                f"needs approval:\n```json\n{json.dumps(spec, indent=2)}\n```\n"
                f"Reply with APPROVE, REJECT, or a constraint to add."
            )
        }
        with httpx.Client(timeout=15.0) as client:
            post_response = client.post(webhook_url, json=message)
        if post_response.status_code < 200 or post_response.status_code >= 300:
            raise ValueError(
                f"Discord webhook post failed with status {post_response.status_code}: {post_response.text}"
            )

        while elapsed < max_poll_seconds:
            if os.path.exists(response_path):
                with open(response_path, "r", encoding="utf-8") as f:
                    decision_payload = json.load(f)
                os.remove(response_path)
                decision = decision_payload.get("decision", "").strip()

                if decision.upper() == "APPROVE":
                    spec["status"] = "approved"
                    return spec

                if decision.upper() == "REJECT":
                    spec["status"] = "rejected"
                    raise ArchitectRejectedError(
                        spec["spec_id"], reason="rejected via Discord approval gate"
                    )

                if decision:
                    spec["constraints"].append(decision)
                    break

            time.sleep(poll_interval_seconds)
            elapsed += poll_interval_seconds
        else:
            raise ValueError(
                f"Discord approval gate timed out after {max_poll_seconds}s for spec '{spec['spec_id']}'"
            )


def run_architect(user_prompt: str) -> ArchitectureSpec:
    """
    Runs the Architect agent end-to-end: LLM decomposition, spec validation,
    persistence, and the blocking human approval gate.
    Raises ArchitectRejectedError if the spec is rejected. Never proceeds
    past a rejection.
    """
    system_prompt = _load_system_prompt()
    raw_response = _call_architect_llm(user_prompt, system_prompt)
    spec = _parse_spec(raw_response)

    _write_spec(spec)
    _log_event("spec_created", {"spec_id": spec["spec_id"], "version": spec["version"]})

    approval_gate_mode = os.getenv("APPROVAL_GATE_MODE", "cli")

    try:
        if approval_gate_mode == "discord":
            approved_spec = _approval_gate_discord(spec)
        else:
            approved_spec = _approval_gate_cli(spec)
    except ArchitectRejectedError as exc:
        _write_spec(spec)
        _log_event(
            "spec_rejected",
            {"spec_id": spec["spec_id"], "version": spec["version"], "reason": exc.reason},
        )
        raise

    _write_spec(approved_spec)
    _log_event(
        "spec_approved",
        {"spec_id": approved_spec["spec_id"], "version": approved_spec["version"]},
    )

    return ArchitectureSpec(**approved_spec)