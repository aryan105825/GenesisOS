"""
agents/llm_client.py

Provider-agnostic LLM call shim for GenesisOS.

Every agent (Architect, Feature Engineer, Security/QA, Product Manager)
routes its LLM calls through call_llm() in this module instead of calling
DashScope or Anthropic directly. This keeps provider selection to a single
env var (LLM_PROVIDER) and a single file, instead of touching every agent
whenever the backup provider needs to be swapped in.

Showrunner (agents/showrunner.py) is NOT routed through this shim -- it
calls DashScope's ImageSynthesis/VideoSynthesis endpoints directly, because
Anthropic has no image or video generation capability. Showrunner requires
DASHSCOPE_API_KEY regardless of LLM_PROVIDER.

Provider selection:
- LLM_PROVIDER=dashscope (default) -> Qwen models via DashScope
- LLM_PROVIDER=anthropic           -> Claude models via Anthropic

Per-task model mapping is defined in MODEL_MAP below. Callers pass a `task`
string identifying which agent is calling, and this module picks the right
model for the active provider.
"""

import os
import base64
from typing import Optional, List, Dict, Any

import dashscope

try:
    import anthropic
except ImportError:
    anthropic = None


class LLMClientError(Exception):
    def __init__(self, message: str, provider: str, task: str):
        self.message = message
        self.provider = provider
        self.task = task
        super().__init__(f"LLMClientError [{provider}/{task}]: {message}")


# Per-task model mapping. "vision" tasks may receive an image_base64 argument.
MODEL_MAP: Dict[str, Dict[str, str]] = {
    "architect": {
        "dashscope": "qwen3.7-max",
        "anthropic": "claude-sonnet-5",
    },
    "engineer": {
        "dashscope": "qwen3.6-flash",
        "anthropic": "claude-haiku-4-5",
    },
    "qa_agent_vision": {
        "dashscope": "qwen3-omni",
        "anthropic": "claude-sonnet-5",
    },
    "product_manager": {
        "dashscope": "qwen3.7-max",
        "anthropic": "claude-sonnet-5",
    },
}

DEFAULT_MAX_TOKENS = 4096


def _resolve_provider(provider: Optional[str]) -> str:
    resolved = provider or os.getenv("LLM_PROVIDER", "dashscope")
    resolved = resolved.strip().lower()
    if resolved not in ("dashscope", "anthropic"):
        raise LLMClientError(
            f"Unsupported LLM_PROVIDER '{resolved}' -- must be 'dashscope' or 'anthropic'",
            resolved,
            "provider_resolution",
        )
    return resolved


def _resolve_model(task: str, provider: str) -> str:
    task_models = MODEL_MAP.get(task)
    if not task_models:
        raise LLMClientError(f"Unknown task '{task}' -- no model mapping defined", provider, task)
    model = task_models.get(provider)
    if not model:
        raise LLMClientError(f"No model configured for task '{task}' under provider '{provider}'", provider, task)
    return model


def strip_json_fences(raw_text: str) -> str:
    """
    Strips a leading/trailing markdown code fence (with an optional 'json'
    language tag) from a raw LLM response. Claude models occasionally wrap
    structured JSON output in fences even when explicitly told not to;
    DashScope/Qwen models generally do not, so this is a safe no-op for them.
    """
    text = raw_text.strip()
    if text.startswith("```"):
        text = text[3:]
        if text.lower().startswith("json"):
            text = text[4:]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()
    return text


def _call_dashscope_text(system_prompt: str, user_message: str, model: str, task: str) -> str:
    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        raise LLMClientError("DASHSCOPE_API_KEY is not set in environment", "dashscope", task)

    dashscope.api_key = api_key

    response = dashscope.Generation.call(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
        result_format="message",
    )

    if response.status_code != 200:
        raise LLMClientError(
            f"DashScope call failed with status {response.status_code}: {response.message}",
            "dashscope",
            task,
        )

    return response.output.choices[0].message.content


def _call_dashscope_vision(
    system_prompt: str, user_message: str, model: str, task: str, image_base64: str, image_media_type: str
) -> str:
    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        raise LLMClientError("DASHSCOPE_API_KEY is not set in environment", "dashscope", task)

    dashscope.api_key = api_key

    response = dashscope.MultiModalConversation.call(
        model=model,
        messages=[
            {"role": "system", "content": [{"text": system_prompt}]},
            {
                "role": "user",
                "content": [
                    {"image": f"data:{image_media_type};base64,{image_base64}"},
                    {"text": user_message},
                ],
            },
        ],
        result_format="message",
    )

    if response.status_code != 200:
        raise LLMClientError(
            f"DashScope vision call failed with status {response.status_code}: {response.message}",
            "dashscope",
            task,
        )

    content = response.output.choices[0].message.content
    if isinstance(content, list):
        return next((c.get("text") for c in content if "text" in c), "")
    return content


def _call_anthropic_text(system_prompt: str, user_message: str, model: str, task: str) -> str:
    if anthropic is None:
        raise LLMClientError(
            "the 'anthropic' package is not installed -- add it to requirements.txt and pip install",
            "anthropic",
            task,
        )

    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise LLMClientError("ANTHROPIC_API_KEY is not set in environment", "anthropic", task)

    client = anthropic.Anthropic(api_key=api_key)

    try:
        response = client.messages.create(
            model=model,
            max_tokens=DEFAULT_MAX_TOKENS,
            system=system_prompt,
            messages=[{"role": "user", "content": user_message}],
        )
    except anthropic.APIError as exc:
        raise LLMClientError(f"Anthropic call failed: {exc}", "anthropic", task)

    text_blocks = [block.text for block in response.content if getattr(block, "type", None) == "text"]
    if not text_blocks:
        raise LLMClientError("Anthropic response contained no text content", "anthropic", task)

    return "\n".join(text_blocks)


def _call_anthropic_vision(
    system_prompt: str, user_message: str, model: str, task: str, image_base64: str, image_media_type: str
) -> str:
    if anthropic is None:
        raise LLMClientError(
            "the 'anthropic' package is not installed -- add it to requirements.txt and pip install",
            "anthropic",
            task,
        )

    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise LLMClientError("ANTHROPIC_API_KEY is not set in environment", "anthropic", task)

    client = anthropic.Anthropic(api_key=api_key)

    try:
        response = client.messages.create(
            model=model,
            max_tokens=DEFAULT_MAX_TOKENS,
            system=system_prompt,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": image_media_type,
                                "data": image_base64,
                            },
                        },
                        {"type": "text", "text": user_message},
                    ],
                }
            ],
        )
    except anthropic.APIError as exc:
        raise LLMClientError(f"Anthropic vision call failed: {exc}", "anthropic", task)

    text_blocks = [block.text for block in response.content if getattr(block, "type", None) == "text"]
    if not text_blocks:
        raise LLMClientError("Anthropic vision response contained no text content", "anthropic", task)

    return "\n".join(text_blocks)


def call_llm(
    system_prompt: str,
    user_message: str,
    task: str,
    provider: Optional[str] = None,
    image_base64: Optional[str] = None,
    image_media_type: str = "image/png",
) -> str:
    """
    Routes an LLM call to the active provider (LLM_PROVIDER env var, or the
    explicit `provider` override) using the model configured for `task` in
    MODEL_MAP. If image_base64 is provided, uses the provider's vision-call
    path and requires a 'qa_agent_vision'-style task mapping to exist.

    Returns the raw text response, with markdown code fences stripped via
    strip_json_fences() applied by the caller as needed (not applied here,
    since not every caller expects JSON).

    Raises LLMClientError on any failure: missing API key, missing package,
    unsupported provider, non-2xx response, or empty response content.
    """
    resolved_provider = _resolve_provider(provider)
    model = _resolve_model(task, resolved_provider)

    if image_base64 is not None:
        if resolved_provider == "dashscope":
            return _call_dashscope_vision(system_prompt, user_message, model, task, image_base64, image_media_type)
        return _call_anthropic_vision(system_prompt, user_message, model, task, image_base64, image_media_type)

    if resolved_provider == "dashscope":
        return _call_dashscope_text(system_prompt, user_message, model, task)
    return _call_anthropic_text(system_prompt, user_message, model, task)


def image_file_to_base64(path: str) -> str:
    """Reads an image file from disk and returns its base64-encoded contents."""
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")
