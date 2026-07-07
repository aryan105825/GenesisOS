"""
agents/product_manager.py

Product Manager agent for GenesisOS. Invoked only when arbitration escalates.
Loads the current Architecture Spec, consults qwen3.7-max (DashScope) or
claude-sonnet-5 (Anthropic backup, selected via LLM_PROVIDER) with the
blocking QAFinding to identify one non-essential feature to cut, applies
exactly that one change, persists the updated spec and the escalation
record, and returns the updated spec.

Pydantic models (ArchitectureSpec, QAFinding, PMEscalation, etc.) are defined
in run_swarm.py and imported from there, per project convention.
"""

import os
import json
import copy
from datetime import datetime, timezone

from run_swarm import ArchitectureSpec, QAFinding, PMEscalation
from agents.llm_client import call_llm, strip_json_fences

PROMPT_PATH = os.path.join("agents", "prompts", "product_manager.txt")
SPECS_DIR = os.path.join("state", "specs")
ESCALATIONS_DIR = os.path.join("state", "escalations")
RUN_LOG_PATH = os.path.join("state", "run_log.jsonl")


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


def _load_current_spec(spec_id: str) -> dict:
    spec_path = os.path.join(SPECS_DIR, f"{spec_id}.json")
    if not os.path.exists(spec_path):
        raise FileNotFoundError(f"No spec found for spec_id '{spec_id}' at {spec_path}")
    with open(spec_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _write_spec(spec: dict) -> str:
    os.makedirs(SPECS_DIR, exist_ok=True)
    spec_path = os.path.join(SPECS_DIR, f"{spec['spec_id']}.json")
    with open(spec_path, "w", encoding="utf-8") as f:
        json.dump(spec, f, indent=2)
    return spec_path


def _write_escalation(pr_id: str, escalation: dict) -> str:
    os.makedirs(ESCALATIONS_DIR, exist_ok=True)
    escalation_path = os.path.join(ESCALATIONS_DIR, f"{pr_id}.json")
    with open(escalation_path, "w", encoding="utf-8") as f:
        json.dump(escalation, f, indent=2)
    return escalation_path


def _call_pm_llm(spec: dict, qa_finding: dict, arbitration_output: dict, system_prompt: str) -> str:
    """
    Calls the active LLM provider (DashScope's qwen3.7-max by default, or
    Anthropic's claude-sonnet-5 when LLM_PROVIDER=anthropic) via the
    provider-agnostic shim in agents/llm_client.py.
    """
    user_message = (
        f"Architecture Spec:\n{json.dumps(spec, indent=2)}\n\n"
        f"QA Findings (blocking):\n{json.dumps(qa_finding, indent=2)}\n\n"
        f"Arbitration Output:\n{json.dumps(arbitration_output, indent=2)}"
    )

    return call_llm(system_prompt=system_prompt, user_message=user_message, task="product_manager")


def _parse_pm_response(raw_response: str) -> dict:
    try:
        parsed = json.loads(strip_json_fences(raw_response))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Product Manager LLM response was not valid JSON: {exc}")

    required_keys = {"spec_id", "version", "action_taken", "justification", "updated_spec"}
    missing = required_keys - parsed.keys()
    if missing:
        raise ValueError(f"Product Manager response missing required keys: {missing}")

    if parsed["action_taken"] not in ("feature_cut", "constraint_relaxed", "reassigned_to_engineer"):
        raise ValueError(f"Invalid action_taken value: {parsed['action_taken']}")

    return parsed


def _compute_spec_diff(original_spec: dict, updated_spec: dict) -> dict:
    """Produces a minimal factual diff summary between the original and updated spec."""
    diff = {}

    if original_spec.get("schema") != updated_spec.get("schema"):
        diff["schema_changed"] = True
        original_entities = {e["entity_name"] for e in original_spec.get("schema", [])}
        updated_entities = {e["entity_name"] for e in updated_spec.get("schema", [])}
        diff["entities_removed"] = list(original_entities - updated_entities)
        diff["entities_added"] = list(updated_entities - original_entities)

    if original_spec.get("constraints") != updated_spec.get("constraints"):
        diff["constraints_changed"] = True
        original_constraints = set(original_spec.get("constraints", []))
        updated_constraints = set(updated_spec.get("constraints", []))
        diff["constraints_removed"] = list(original_constraints - updated_constraints)
        diff["constraints_added"] = list(updated_constraints - original_constraints)

    diff["version_from"] = original_spec.get("version")
    diff["version_to"] = updated_spec.get("version")

    return diff


def run_product_manager(escalation: dict) -> ArchitectureSpec:
    """
    Runs the Product Manager agent for a single escalation cycle.
    escalation is expected to be a PMEscalation-shaped dict with keys:
    pr_id, spec_id, qa_finding, arbitration_output, action_taken (None on input).

    Applies exactly one intervention (feature_cut, constraint_relaxed, or
    reassigned_to_engineer), persists the updated spec and the completed
    escalation record, and returns the updated ArchitectureSpec.
    """
    spec_id = escalation["spec_id"]
    pr_id = escalation["pr_id"]
    qa_finding = escalation["qa_finding"]
    arbitration_output = escalation["arbitration_output"]

    system_prompt = _load_system_prompt()
    current_spec = _load_current_spec(spec_id)
    original_spec_snapshot = copy.deepcopy(current_spec)

    raw_response = _call_pm_llm(current_spec, qa_finding, arbitration_output, system_prompt)
    parsed = _parse_pm_response(raw_response)

    updated_spec = parsed["updated_spec"]
    updated_spec["spec_id"] = spec_id
    updated_spec["version"] = parsed["version"]

    _write_spec(updated_spec)

    spec_diff = _compute_spec_diff(original_spec_snapshot, updated_spec)

    completed_escalation = PMEscalation(
        pr_id=pr_id,
        spec_id=spec_id,
        qa_finding=qa_finding,
        arbitration_output=arbitration_output,
        action_taken=parsed["action_taken"],
        justification=parsed["justification"],
        spec_diff=spec_diff,
    )

    _write_escalation(pr_id, completed_escalation)

    _log_event(
        "pm_escalation",
        {
            "pr_id": pr_id,
            "spec_id": spec_id,
            "action_taken": parsed["action_taken"],
            "version_from": original_spec_snapshot.get("version"),
            "version_to": updated_spec.get("version"),
        },
    )

    return ArchitectureSpec(**updated_spec)