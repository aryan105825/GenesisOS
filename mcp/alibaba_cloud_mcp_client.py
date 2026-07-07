"""
mcp/alibaba_cloud_mcp_client.py

Thin Alibaba Cloud CLI MCP client for GenesisOS. Handles SSH-based operations
against the pre-provisioned ECS deployment target and polling of the
post-deploy health check endpoint.

Auth is read directly from ALIBABA_CLOUD_ACCESS_KEY_ID and
ALIBABA_CLOUD_ACCESS_KEY_SECRET via os.getenv(), per project convention
(no separate config module). These credentials are used to authenticate the
underlying Alibaba Cloud CLI MCP session; SSH itself authenticates via the
provided private key path.
"""

import os
import time
import httpx
import paramiko


class AlibabaCloudMCPError(Exception):
    def __init__(self, message: str, step: str):
        self.message = message
        self.step = step
        super().__init__(f"AlibabaCloudMCPError [{step}]: {message}")


def _require_credentials() -> tuple:
    access_key_id = os.getenv("ALIBABA_CLOUD_ACCESS_KEY_ID")
    access_key_secret = os.getenv("ALIBABA_CLOUD_ACCESS_KEY_SECRET")
    if not access_key_id or not access_key_secret:
        raise AlibabaCloudMCPError(
            "ALIBABA_CLOUD_ACCESS_KEY_ID and/or ALIBABA_CLOUD_ACCESS_KEY_SECRET not set",
            "ssh_connect",
        )
    return access_key_id, access_key_secret


def health_check() -> bool:
    """
    Returns True if Alibaba Cloud credentials are present and structurally
    valid (non-empty). This does not guarantee ECS reachability — that is
    verified separately via ssh_exec or poll_health_endpoint.
    """
    access_key_id = os.getenv("ALIBABA_CLOUD_ACCESS_KEY_ID")
    access_key_secret = os.getenv("ALIBABA_CLOUD_ACCESS_KEY_SECRET")
    return bool(access_key_id) and bool(access_key_secret)


def ssh_exec(host: str, key_path: str, command: str) -> tuple:
    """
    Executes `command` on `host` over SSH using the private key at `key_path`.
    Returns (exit_code, stdout).
    Raises AlibabaCloudMCPError(step="ssh_connect") on connection failure,
    or wraps command execution failures with step="git_pull" if the command
    appears to be a git pull, otherwise step="ssh_connect" for generic exec issues.
    """
    _require_credentials()

    if not os.path.exists(key_path):
        raise AlibabaCloudMCPError(f"SSH key not found at {key_path}", "ssh_connect")

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())

    try:
        client.connect(hostname=host, username="root", key_filename=key_path, timeout=15)
    except (paramiko.SSHException, OSError) as exc:
        raise AlibabaCloudMCPError(f"failed to connect to {host}: {exc}", "ssh_connect")

    try:
        stdin, stdout, stderr = client.exec_command(command, timeout=60)
        exit_code = stdout.channel.recv_exit_status()
        stdout_text = stdout.read().decode("utf-8", errors="replace")
        stderr_text = stderr.read().decode("utf-8", errors="replace")
    except (paramiko.SSHException, OSError) as exc:
        client.close()
        failing_step = "git_pull" if "git pull" in command else "ssh_connect"
        raise AlibabaCloudMCPError(f"command execution failed: {exc}", failing_step)

    client.close()

    if exit_code != 0:
        failing_step = "git_pull" if "git pull" in command else "ssh_connect"
        raise AlibabaCloudMCPError(
            f"command exited with code {exit_code}: {stderr_text.strip() or stdout_text.strip()}",
            failing_step,
        )

    return exit_code, stdout_text


def restart_service(host: str, key_path: str, service: str) -> bool:
    """
    Restarts `service` on `host` via systemctl over SSH.
    Returns True on success. Raises AlibabaCloudMCPError(step="service_restart")
    on failure.
    """
    command = f"sudo systemctl restart {service}"
    try:
        exit_code, _ = ssh_exec(host, key_path, command)
    except AlibabaCloudMCPError as exc:
        raise AlibabaCloudMCPError(
            f"failed to restart service '{service}': {exc.message}", "service_restart"
        )

    if exit_code != 0:
        raise AlibabaCloudMCPError(
            f"systemctl restart '{service}' exited with code {exit_code}", "service_restart"
        )

    return True


def poll_health_endpoint(url: str, timeout_seconds: int) -> bool:
    """
    Polls `url` until it returns HTTP 200 or `timeout_seconds` elapses.
    Returns True if a 200 response was observed within the timeout.
    Raises AlibabaCloudMCPError(step="health_check") if the timeout elapses
    without a successful response.
    """
    deadline = time.monotonic() + timeout_seconds
    last_error = None

    with httpx.Client(timeout=5.0) as client:
        while time.monotonic() < deadline:
            try:
                response = client.get(url)
                if response.status_code == 200:
                    return True
                last_error = f"received status {response.status_code}"
            except httpx.RequestError as exc:
                last_error = str(exc)
            time.sleep(2)

    raise AlibabaCloudMCPError(
        f"health check at {url} did not return 200 within {timeout_seconds}s (last error: {last_error})",
        "health_check",
    )