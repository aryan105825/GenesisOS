"""
mcp/playwright_mcp_client.py

Thin Playwright MCP client for GenesisOS. Talks to a locally running
Playwright MCP server, expected at http://localhost:3000, over HTTP via httpx.
The Playwright MCP server itself is responsible for driving a real browser
(navigation + screenshot capture); this client only wraps the HTTP contract.

NOTE: This client assumes a Playwright MCP server process is already running
locally on port 3000 (started separately, outside this module's responsibility).
"""

import os
import httpx

PLAYWRIGHT_MCP_BASE_URL = os.getenv("PLAYWRIGHT_MCP_BASE_URL", "http://localhost:3000")
DEFAULT_TIMEOUT_SECONDS = 30.0


class PlaywrightMCPError(Exception):
    def __init__(self, message: str):
        self.message = message
        super().__init__(f"PlaywrightMCPError: {message}")


def health_check() -> bool:
    """
    Returns True if the local Playwright MCP server is reachable and healthy.
    Returns False (never raises) if the server is unreachable, so callers in
    run_swarm.py can handle the fallback path without a try/except.
    """
    try:
        with httpx.Client(timeout=5.0) as client:
            response = client.get(f"{PLAYWRIGHT_MCP_BASE_URL}/health")
    except httpx.RequestError:
        return False

    if response.status_code == 200:
        return True
    return False


def screenshot(url: str, output_path: str) -> str:
    """
    Requests a screenshot of `url` from the Playwright MCP server and writes
    the resulting image bytes to `output_path`. Returns `output_path` on success.
    Raises PlaywrightMCPError on any failure (unreachable server, non-2xx
    response, empty/invalid image payload, or filesystem write failure).
    """
    try:
        with httpx.Client(timeout=DEFAULT_TIMEOUT_SECONDS) as client:
            response = client.post(
                f"{PLAYWRIGHT_MCP_BASE_URL}/screenshot",
                json={"url": url},
            )
    except httpx.RequestError as exc:
        raise PlaywrightMCPError(f"network error contacting Playwright MCP server: {exc}")

    if response.status_code < 200 or response.status_code >= 300:
        raise PlaywrightMCPError(
            f"screenshot request failed with status {response.status_code}: {response.text}"
        )

    image_bytes = response.content
    if not image_bytes:
        raise PlaywrightMCPError(f"empty image payload returned for url={url}")

    try:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        with open(output_path, "wb") as f:
            f.write(image_bytes)
    except OSError as exc:
        raise PlaywrightMCPError(f"failed to write screenshot to {output_path}: {exc}")

    return output_path