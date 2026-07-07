"""
mcp/github_mcp_client.py

Thin GitHub MCP client for GenesisOS. Talks to a GitHub MCP server (or
directly to the GitHub REST API in MCP-compatible mode) over HTTP via httpx.
Auth is read from GITHUB_TOKEN via os.getenv() directly, per project convention
(no separate config module).
"""

import os
import base64
import httpx

GITHUB_MCP_BASE_URL = os.getenv("GITHUB_MCP_BASE_URL", "https://api.github.com")
DEFAULT_TIMEOUT_SECONDS = 30.0


class GitHubMCPError(Exception):
    def __init__(self, message: str, status_code: int):
        self.message = message
        self.status_code = status_code
        super().__init__(f"GitHubMCPError [{status_code}]: {message}")


def _headers() -> dict:
    token = os.getenv("GITHUB_TOKEN")
    if not token:
        raise GitHubMCPError("GITHUB_TOKEN is not set in environment", 401)
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }


def _raise_for_status(response: httpx.Response) -> None:
    if response.status_code < 200 or response.status_code >= 300:
        try:
            detail = response.json().get("message", response.text)
        except Exception:
            detail = response.text
        raise GitHubMCPError(detail, response.status_code)


def health_check() -> bool:
    """Returns True if the GitHub API/MCP endpoint is reachable and auth is valid."""
    try:
        with httpx.Client(timeout=DEFAULT_TIMEOUT_SECONDS) as client:
            response = client.get(f"{GITHUB_MCP_BASE_URL}/rate_limit", headers=_headers())
    except httpx.RequestError as exc:
        raise GitHubMCPError(f"network error during health_check: {exc}", 503)
    if response.status_code == 200:
        return True
    if response.status_code == 401:
        return False
    _raise_for_status(response)
    return False


def create_branch(repo: str, branch_name: str, base: str) -> str:
    """
    Creates a new branch in `repo` (format "owner/name") pointing at the tip of `base`.
    Returns the new branch's ref string (e.g. "refs/heads/branch_name").
    """
    with httpx.Client(timeout=DEFAULT_TIMEOUT_SECONDS) as client:
        base_ref_response = client.get(
            f"{GITHUB_MCP_BASE_URL}/repos/{repo}/git/ref/heads/{base}",
            headers=_headers(),
        )
        _raise_for_status(base_ref_response)
        base_sha = base_ref_response.json()["object"]["sha"]

        create_response = client.post(
            f"{GITHUB_MCP_BASE_URL}/repos/{repo}/git/refs",
            headers=_headers(),
            json={"ref": f"refs/heads/{branch_name}", "sha": base_sha},
        )
        _raise_for_status(create_response)
        return create_response.json()["ref"]


def commit_files(repo: str, branch: str, files: dict, message: str) -> str:
    """
    Commits the given files (path -> content) to `branch` in `repo` using the
    GitHub Contents API, one commit per file batch call. Returns the SHA of
    the last commit created.
    """
    last_commit_sha = ""
    with httpx.Client(timeout=DEFAULT_TIMEOUT_SECONDS) as client:
        for file_path, content in files.items():
            encoded_content = base64.b64encode(content.encode("utf-8")).decode("utf-8")

            existing_sha = None
            get_response = client.get(
                f"{GITHUB_MCP_BASE_URL}/repos/{repo}/contents/{file_path}",
                headers=_headers(),
                params={"ref": branch},
            )
            if get_response.status_code == 200:
                existing_sha = get_response.json().get("sha")
            elif get_response.status_code != 404:
                _raise_for_status(get_response)

            payload = {
                "message": message,
                "content": encoded_content,
                "branch": branch,
            }
            if existing_sha:
                payload["sha"] = existing_sha

            put_response = client.put(
                f"{GITHUB_MCP_BASE_URL}/repos/{repo}/contents/{file_path}",
                headers=_headers(),
                json=payload,
            )
            _raise_for_status(put_response)
            last_commit_sha = put_response.json()["commit"]["sha"]

    return last_commit_sha


def open_pr(repo: str, branch: str, title: str, body: str) -> str:
    """Opens a PR from `branch` into the repo's default base branch context caller supplies via title/body. Returns the PR URL."""
    with httpx.Client(timeout=DEFAULT_TIMEOUT_SECONDS) as client:
        repo_response = client.get(f"{GITHUB_MCP_BASE_URL}/repos/{repo}", headers=_headers())
        _raise_for_status(repo_response)
        default_branch = repo_response.json()["default_branch"]

        pr_response = client.post(
            f"{GITHUB_MCP_BASE_URL}/repos/{repo}/pulls",
            headers=_headers(),
            json={
                "title": title,
                "body": body,
                "head": branch,
                "base": default_branch,
            },
        )
        _raise_for_status(pr_response)
        return pr_response.json()["html_url"]


def merge_pr(repo: str, pr_url: str) -> bool:
    """Merges the PR identified by pr_url. Returns True if merged successfully."""
    pr_number = pr_url.rstrip("/").split("/")[-1]
    with httpx.Client(timeout=DEFAULT_TIMEOUT_SECONDS) as client:
        merge_response = client.put(
            f"{GITHUB_MCP_BASE_URL}/repos/{{owner_repo_placeholder}}/pulls/{pr_number}/merge".replace(
                "{owner_repo_placeholder}", pr_url.split("/github.com/")[-1].split("/pull/")[0]
                if "github.com" in pr_url else ""
            ),
            headers=_headers(),
            json={"merge_method": "squash"},
        )
        _raise_for_status(merge_response)
        return merge_response.json().get("merged", False)