"""
agents/showrunner.py

Showrunner agent for GenesisOS. Runs only after a stable build has been
confirmed. Generates a logo and hero image via wan2.7-image-pro and a promo
video via the happyhorse video endpoint (both through DashScope), then
writes all resulting asset paths to state/showrunner_assets.json.

Failures here must NEVER block deployment -- every external call is wrapped
in try/except and failures are recorded, not raised.

NOTE ON LLM_PROVIDER: Showrunner intentionally does NOT go through
agents/llm_client.py's provider shim. Anthropic/Claude has no image or video
generation capability, so there is no backup provider for this agent --
it always requires a valid DASHSCOPE_API_KEY, regardless of the LLM_PROVIDER
setting used by the other agents.

Pydantic models (ArchitectureSpec, ShowrunnerAssets, etc.) are defined in
run_swarm.py and imported from there, per project convention.
"""

import os
import json
import asyncio
import dashscope
from datetime import datetime, timezone

from run_swarm import ArchitectureSpec

RUN_LOG_PATH = os.path.join("state", "run_log.jsonl")
ASSETS_OUTPUT_PATH = os.path.join("state", "showrunner_assets.json")
ASSETS_DIR = os.path.join("state", "assets")


def _log_event(event_type: str, payload: dict) -> None:
    os.makedirs(os.path.dirname(RUN_LOG_PATH), exist_ok=True)
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event": event_type,
        **payload,
    }
    with open(RUN_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def _derive_product_name(prompt: str) -> str:
    """Derives a short product name from the spec's original one-sentence prompt."""
    words = prompt.strip().split()
    name_words = [w.strip(".,!?").capitalize() for w in words[:4]]
    return " ".join(name_words) if name_words else "Untitled Product"


async def _generate_image_asset(asset_type: str, prompt_text: str) -> dict:
    """
    Calls wan2.7-image-pro via DashScope to generate a single image asset.
    Returns an asset dict with status 'success' or 'failed'. Never raises.
    """
    api_key = os.getenv("DASHSCOPE_API_KEY")
    try:
        if not api_key:
            raise ValueError("DASHSCOPE_API_KEY is not set in environment")

        dashscope.api_key = api_key

        response = await asyncio.to_thread(
            dashscope.ImageSynthesis.call,
            model="wan2.7-image-pro",
            prompt=prompt_text,
            n=1,
        )

        if response.status_code != 200:
            raise ValueError(
                f"wan2.7-image-pro call failed with status {response.status_code}: {response.message}"
            )

        image_url = response.output.results[0].url
        os.makedirs(ASSETS_DIR, exist_ok=True)
        asset_path = os.path.join(ASSETS_DIR, f"{asset_type}.png")

        import httpx
        with httpx.Client(timeout=60.0) as client:
            image_response = client.get(image_url)
            image_response.raise_for_status()
            with open(asset_path, "wb") as f:
                f.write(image_response.content)

        return {
            "asset_type": asset_type,
            "path": asset_path,
            "generator": "wan2.7-image-pro",
            "status": "success",
        }
    except Exception as exc:
        _log_event("showrunner_failed", {"asset_type": asset_type, "generator": "wan2.7-image-pro", "error": str(exc)})
        return {
            "asset_type": asset_type,
            "path": "",
            "generator": "wan2.7-image-pro",
            "status": "failed",
        }


async def _generate_video_asset(product_name: str, ui_description: str) -> dict:
    """
    Calls the happyhorse video endpoint via DashScope to generate a promo
    video. Returns an asset dict with status 'success' or 'failed'. Never raises.
    """
    api_key = os.getenv("DASHSCOPE_API_KEY")
    try:
        if not api_key:
            raise ValueError("DASHSCOPE_API_KEY is not set in environment")

        dashscope.api_key = api_key

        prompt_text = (
            f"Short promotional video for '{product_name}'. "
            f"Product interface: {ui_description}"
        )

        response = await asyncio.to_thread(
            dashscope.VideoSynthesis.call,
            model="happyhorse",
            prompt=prompt_text,
        )

        if response.status_code != 200:
            raise ValueError(
                f"happyhorse call failed with status {response.status_code}: {response.message}"
            )

        video_url = response.output.video_url
        os.makedirs(ASSETS_DIR, exist_ok=True)
        asset_path = os.path.join(ASSETS_DIR, "promo_video.mp4")

        import httpx
        with httpx.Client(timeout=120.0) as client:
            video_response = client.get(video_url)
            video_response.raise_for_status()
            with open(asset_path, "wb") as f:
                f.write(video_response.content)

        return {
            "asset_type": "promo_video",
            "path": asset_path,
            "generator": "happyhorse",
            "status": "success",
        }
    except Exception as exc:
        _log_event("showrunner_failed", {"asset_type": "promo_video", "generator": "happyhorse", "error": str(exc)})
        return {
            "asset_type": "promo_video",
            "path": "",
            "generator": "happyhorse",
            "status": "failed",
        }


def _write_assets_file(spec_id: str, assets: list, notes: str) -> None:
    payload = {
        "spec_id": spec_id,
        "assets": assets,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "notes": notes,
    }
    os.makedirs(os.path.dirname(ASSETS_OUTPUT_PATH), exist_ok=True)
    with open(ASSETS_OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


async def run(spec: dict) -> dict:
    """
    Runs the Showrunner agent against a stable, committed spec/build.
    Generates a logo, hero image, and promo video. Any failure in any
    individual asset generation is caught, logged, and skipped -- this
    function never raises and never blocks deployment.
    Returns the final assets payload written to state/showrunner_assets.json.
    """
    spec_id = spec.get("spec_id", "unknown")
    notes = ""
    assets = []

    try:
        product_name = _derive_product_name(spec.get("prompt", ""))
        ui_description = spec.get("ui_wireframe_description", "")

        logo_prompt = f"Minimal, modern logo for a product called '{product_name}'."
        hero_prompt = (
            f"Hero UI image for '{product_name}'. Interface description: {ui_description}"
        )

        logo_asset = await _generate_image_asset("logo", logo_prompt)
        hero_asset = await _generate_image_asset("ui_image", hero_prompt)
        video_asset = await _generate_video_asset(product_name, ui_description)

        assets = [logo_asset, hero_asset, video_asset]

        failed_assets = [a["asset_type"] for a in assets if a["status"] == "failed"]
        if failed_assets:
            notes = f"Failed to generate: {', '.join(failed_assets)}."

    except Exception as exc:
        notes = f"Showrunner encountered an unexpected error: {exc}"
        _log_event("showrunner_failed", {"spec_id": spec_id, "error": str(exc)})

    _write_assets_file(spec_id, assets, notes)

    _log_event(
        "showrunner_complete",
        {
            "spec_id": spec_id,
            "asset_count": len(assets),
            "succeeded": sum(1 for a in assets if a.get("status") == "success"),
            "failed": sum(1 for a in assets if a.get("status") == "failed"),
        },
    )

    return {
        "spec_id": spec_id,
        "assets": assets,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "notes": notes,
    }