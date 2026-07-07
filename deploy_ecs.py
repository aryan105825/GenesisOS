"""
deploy_ecs.py

DevOps deployment script for GenesisOS.

PREREQUISITES (human-provisioned, NOT handled by this script):
This script assumes the target ECS instance, its VPC, its security groups,
the SSH key pair used to access it, and both Docker and Nginx on the
instance have already been provisioned and configured by a human operator
ahead of time. This script does NOT create, configure, or provision any of
the ECS instance, VPC, security groups, SSH key, Docker installation, or
Nginx installation. It only connects to an already-running, pre-provisioned
instance and deploys the latest application code to it.

Deployment sequence:
  1. Health-check the Alibaba Cloud MCP client itself (credentials present).
  2. SSH into the ECS host and git pull the target repo.
  3. Restart the Docker and Nginx services via systemctl over SSH.
  4. Poll the application's health check endpoint until it responds 200 OK
     or the configured timeout elapses.

Env vars consumed directly via os.getenv(): ALIBABA_CLOUD_ECS_HOST,
ALIBABA_CLOUD_ECS_SSH_KEY_PATH, HEALTH_CHECK_TIMEOUT_SECONDS.
"""

import os
import json
from datetime import datetime, timezone

from mcp.alibaba_cloud_mcp_client import (
    health_check,
    ssh_exec,
    restart_service,
    poll_health_endpoint,
    AlibabaCloudMCPError,
)

RUN_LOG_PATH = os.path.join("state", "run_log.jsonl")


class DeploymentFailure(Exception):
    def __init__(self, step: str, detail: str = ""):
        self.step = step
        self.detail = detail
        super().__init__(f"DeploymentFailure at step '{step}': {detail}".strip())


def _log_event(event_type: str, payload: dict) -> None:
    os.makedirs(os.path.dirname(RUN_LOG_PATH), exist_ok=True)
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event": event_type,
        **payload,
    }
    with open(RUN_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


async def deploy(repo_url: str, health_url: str) -> bool:
    """
    Deploys the latest application code to the pre-provisioned ECS instance.
    Raises DeploymentFailure(step=...) on any failure, naming the exact step
    that failed: "health_check", "git_pull", "service_restart", or
    "health_check_poll". Never catches AlibabaCloudMCPError silently.
    Returns True only if every step succeeds.
    """
    ecs_host = os.getenv("ALIBABA_CLOUD_ECS_HOST")
    ssh_key_path = os.getenv("ALIBABA_CLOUD_ECS_SSH_KEY_PATH")
    health_check_timeout_seconds = int(os.getenv("HEALTH_CHECK_TIMEOUT_SECONDS", "30"))

    if not ecs_host:
        raise DeploymentFailure("health_check", "ALIBABA_CLOUD_ECS_HOST is not set")
    if not ssh_key_path:
        raise DeploymentFailure("health_check", "ALIBABA_CLOUD_ECS_SSH_KEY_PATH is not set")

    # Step 1: health-check the Alibaba Cloud MCP client (credentials present).
    if not health_check():
        _log_event("deployment_failed", {"step": "health_check", "repo_url": repo_url})
        raise DeploymentFailure("health_check", "Alibaba Cloud MCP client health_check() returned False")

    # Step 2: SSH in and git pull the target repo.
    try:
        exit_code, stdout = ssh_exec(ecs_host, ssh_key_path, f"cd /srv/app && git pull {repo_url}")
    except AlibabaCloudMCPError as exc:
        _log_event("deployment_failed", {"step": "git_pull", "error": exc.message})
        raise DeploymentFailure("git_pull", exc.message)

    if exit_code != 0:
        _log_event("deployment_failed", {"step": "git_pull", "exit_code": exit_code, "stdout": stdout})
        raise DeploymentFailure("git_pull", f"git pull exited with code {exit_code}: {stdout}")

    # Step 3: restart Docker and Nginx services.
    try:
        restart_service(ecs_host, ssh_key_path, "docker")
        restart_service(ecs_host, ssh_key_path, "nginx")
    except AlibabaCloudMCPError as exc:
        _log_event("deployment_failed", {"step": "service_restart", "error": exc.message})
        raise DeploymentFailure("service_restart", exc.message)

    # Step 4: poll the application health check endpoint.
    try:
        poll_health_endpoint(health_url, health_check_timeout_seconds)
    except AlibabaCloudMCPError as exc:
        _log_event("deployment_failed", {"step": "health_check_poll", "error": exc.message})
        raise DeploymentFailure("health_check_poll", exc.message)

    _log_event(
        "deployment_succeeded",
        {"repo_url": repo_url, "health_url": health_url, "ecs_host": ecs_host},
    )

    return True