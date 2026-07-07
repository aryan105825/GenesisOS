"""
run_swarm.py

GenesisOS orchestrator. Defines all Pydantic v2 data contract models used
across agents (imported from here by architect.py, engineer.py, qa_agent.py,
product_manager.py, showrunner.py, deploy_ecs.py) and runs the full
multi-agent negotiation loop end-to-end from a one-sentence product prompt
to a deployed application.

All env vars are loaded via load_dotenv() at module top and read directly
via os.getenv() throughout the codebase -- no separate config module.
"""

import os
import sys
import json
import argparse
import asyncio
import subprocess
from datetime import datetime, timezone
from typing import List, Dict, Optional, Literal, Any

from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()

RUN_LOG_PATH = os.path.join("state", "run_log.jsonl")
MAX_ARBITRATION_LOOPS = 5


# ---------------------------------------------------------------------------
# Pydantic v2 data contract models -- imported from this module by agents.
# ---------------------------------------------------------------------------

class StackChoice(BaseModel):
    frontend: str
    backend: str
    database: str


class EntityField(BaseModel):
    field_name: str
    field_type: str


class EntitySchema(BaseModel):
    entity_name: str
    fields: List[EntityField]


class ArchitectureSpec(BaseModel):
    spec_id: str
    prompt: str
    stack: StackChoice
    schema: List[EntitySchema]
    ui_wireframe_description: str
    constraints: List[str]
    status: Literal["pending_approval", "approved", "rejected"]
    version: int


class PullRequest(BaseModel):
    pr_id: str
    spec_id: str
    diff: str
    files_changed: List[str]
    commit_message: str


class LintFinding(BaseModel):
    file: str
    line: int
    severity: Literal["critical", "high", "medium", "low", "info"]
    category: str
    description: str


class VisualFinding(BaseModel):
    file: str
    line: int
    severity: Literal["critical", "high", "medium", "low", "info"]
    category: str
    description: str


class QAFinding(BaseModel):
    pr_id: str
    spec_id: str
    blocked: bool
    findings: List[Dict[str, Any]]
    summary: str


class ArbitrationScore(BaseModel):
    complexity_delta: float
    lint_severity_score: float
    latency_overage_ms: float
    weighted_score: float
    threshold: float
    decision: Literal["commit", "escalate_to_pm"]


class PMEscalation(BaseModel):
    pr_id: str
    spec_id: str
    qa_finding: Dict[str, Any]
    arbitration_output: Dict[str, Any]
    action_taken: Optional[Literal["feature_cut", "constraint_relaxed", "reassigned_to_engineer"]] = None
    justification: Optional[str] = None
    spec_diff: Optional[Dict[str, Any]] = None


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def log_event(event_type: str, payload: dict) -> None:
    os.makedirs(os.path.dirname(RUN_LOG_PATH), exist_ok=True)
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event_type": event_type,
        "payload": payload,
    }
    with open(RUN_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


# ---------------------------------------------------------------------------
# MCP health checks
# ---------------------------------------------------------------------------

def _run_mcp_health_checks() -> None:
    from mcp import github_mcp_client, playwright_mcp_client, alibaba_cloud_mcp_client

    github_ok = github_mcp_client.health_check()
    log_event("mcp_health_checked", {"client": "github", "healthy": github_ok})

    playwright_ok = playwright_mcp_client.health_check()
    log_event("mcp_health_checked", {"client": "playwright", "healthy": playwright_ok})

    try:
        alibaba_ok = alibaba_cloud_mcp_client.health_check()
        log_event("mcp_health_checked", {"client": "alibaba_cloud", "healthy": alibaba_ok})
        if not alibaba_ok:
            raise alibaba_cloud_mcp_client.AlibabaCloudMCPError(
                "credentials missing or invalid", "health_check"
            )
    except alibaba_cloud_mcp_client.AlibabaCloudMCPError as exc:
        log_event("mcp_health_failed", {"client": "alibaba_cloud", "step": exc.step, "message": exc.message})
        _invoke_docker_compose_fallback(reason="alibaba_cloud_mcp_health_check_failed")


def _invoke_docker_compose_fallback(reason: str) -> None:
    log_event("fallback_invoked", {"reason": reason, "command": "docker-compose up -d"})
    try:
        result = subprocess.run(
            ["docker-compose", "up", "-d"],
            capture_output=True,
            text=True,
            timeout=180,
        )
        log_event(
            "docker_compose_fallback_result",
            {"returncode": result.returncode, "stdout": result.stdout[-2000:], "stderr": result.stderr[-2000:]},
        )
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        log_event("docker_compose_fallback_failed", {"error": str(exc)})


# ---------------------------------------------------------------------------
# Main orchestration
# ---------------------------------------------------------------------------

def _measure_latency_ms(health_url: str) -> float:
    """Measures observed latency against the staged build's health/test harness."""
    import time
    import httpx

    start = time.monotonic()
    try:
        with httpx.Client(timeout=10.0) as client:
            client.get(health_url)
    except httpx.RequestError:
        pass
    return (time.monotonic() - start) * 1000.0


def run(prompt: str, skip_deploy: bool, local_only: bool) -> None:
    from agents.architect import run_architect, ArchitectRejectedError
    from agents.engineer import run_engineer
    from agents.qa_agent import run_qa_agent
    from agents.product_manager import run_product_manager
    from agents import showrunner
    from arbitration.score_fix import score_and_decide
    import deploy_ecs

    log_event("run_started", {"prompt": prompt, "skip_deploy": skip_deploy, "local_only": local_only})

    # Step 1: MCP health checks
    _run_mcp_health_checks()

    # Step 2: Architect
    try:
        approved_spec = run_architect(prompt)
    except ArchitectRejectedError as exc:
        log_event("run_aborted", {"reason": "architect_rejected", "spec_id": exc.spec_id, "detail": exc.reason})
        print(f"Run aborted: Architecture Spec '{exc.spec_id}' was rejected.")
        sys.exit(0)

    spec_dict = approved_spec.model_dump()
    staged_build_url = os.getenv("STAGED_BUILD_URL", "http://localhost:8000")
    latency_budget_ms = float(os.getenv("LATENCY_BUDGET_MS", "2000"))

    # Step 3: Engineer / QA / Arbitration loop
    pull_request_dict = None
    qa_finding_dict = None
    final_decision = None

    for iteration in range(1, MAX_ARBITRATION_LOOPS + 1):
        log_event("arbitration_loop_iteration", {"iteration": iteration, "spec_id": spec_dict["spec_id"]})

        if qa_finding_dict is None:
            pull_request = run_engineer(spec_dict)
        else:
            pull_request = run_engineer(spec_dict, qa_finding=qa_finding_dict)
        pull_request_dict = pull_request.model_dump()

        qa_finding = run_qa_agent(pull_request_dict)
        qa_finding_dict = qa_finding.model_dump()

        measured_latency_ms = _measure_latency_ms(staged_build_url)

        arbitration_result = score_and_decide(
            qa_finding_dict,
            {"diff": pull_request_dict["diff"], "findings": qa_finding_dict["findings"]},
            measured_latency_ms,
        )

        log_event(
            "arbitration_scored",
            {
                "iteration": iteration,
                "pr_id": pull_request_dict["pr_id"],
                "decision": arbitration_result["decision"],
                "weighted_score": arbitration_result["weighted_score"],
            },
        )

        final_decision = arbitration_result["decision"]

        if final_decision == "commit":
            break

        escalation = {
            "pr_id": pull_request_dict["pr_id"],
            "spec_id": spec_dict["spec_id"],
            "qa_finding": qa_finding_dict,
            "arbitration_output": arbitration_result,
            "action_taken": None,
        }
        updated_spec = run_product_manager(escalation)
        spec_dict = updated_spec.model_dump()
        qa_finding_dict = None
    else:
        log_event("loop_cap_reached", {"spec_id": spec_dict["spec_id"], "max_iterations": MAX_ARBITRATION_LOOPS})
        print(f"Run aborted: arbitration loop cap ({MAX_ARBITRATION_LOOPS}) reached without convergence.")
        sys.exit(1)

    # Step 4: Showrunner (never blocks flow)
    try:
        asyncio.run(showrunner.run(spec_dict))
    except Exception as exc:
        log_event("showrunner_unexpected_error", {"spec_id": spec_dict["spec_id"], "error": str(exc)})

    # Step 5: Deploy
    deployment_status = "skipped"
    if not skip_deploy and not local_only:
        repo_url = os.getenv("DEPLOY_REPO_URL", "")
        health_url = os.getenv("DEPLOY_HEALTH_URL", staged_build_url)
        try:
            asyncio.run(deploy_ecs.deploy(repo_url, health_url))
            deployment_status = "success"
        except deploy_ecs.DeploymentFailure as exc:
            log_event("deploy_failed", {"step": exc.step, "detail": exc.detail})
            _invoke_docker_compose_fallback(reason=f"deploy_failure_at_{exc.step}")
            deployment_status = "fallback"

    # Step 6: Run complete
    log_event(
        "run_complete",
        {
            "spec_id": spec_dict["spec_id"],
            "final_arbitration_decision": final_decision,
            "deployment_status": deployment_status,
        },
    )
    print(f"Run complete. spec_id={spec_dict['spec_id']} deployment_status={deployment_status}")


def main() -> None:
    parser = argparse.ArgumentParser(description="GenesisOS multi-agent orchestrator")
    parser.add_argument("--prompt", type=str, required=True, help="One-sentence product brief")
    parser.add_argument("--skip-deploy", action="store_true", help="Skip the deployment step entirely")
    parser.add_argument("--local-only", action="store_true", help="Run pipeline without any deployment")
    args = parser.parse_args()

    run(prompt=args.prompt, skip_deploy=args.skip_deploy, local_only=args.local_only)


if __name__ == "__main__":
    main()