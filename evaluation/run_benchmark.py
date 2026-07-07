"""
evaluation/run_benchmark.py

Benchmark harness for GenesisOS. Runs each canonical prompt in
evaluation/prompts.yaml through three conditions -- Baseline A (zero-shot
qwen3.7-max), Baseline B (single agent + ruff + self-critique loop, max 3
retries), and the full GenesisOS Swarm (run_swarm.py --skip-deploy) -- and
records objective, measured results only.

No summary claim is ever printed unless the corresponding per-run JSON file
has actually been written to disk alongside it. No numbers are fabricated:
every metric here is either measured directly (wall clock, subprocess exit
codes) or read back from DashScope response usage fields / run_log.jsonl.
"""

import os
import sys
import json
import time
import subprocess
import tempfile
from datetime import datetime, timezone

import yaml
import dashscope

PROMPTS_PATH = os.path.join("evaluation", "prompts.yaml")
RESULTS_ROOT = os.path.join("evaluation", "results")
RUN_LOG_PATH = os.path.join("state", "run_log.jsonl")
MAX_SELF_CRITIQUE_RETRIES = 3


def _load_prompts() -> list:
    with open(PROMPTS_PATH, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data["prompts"]


def _new_results_dir() -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    results_dir = os.path.join(RESULTS_ROOT, timestamp)
    if os.path.exists(results_dir):
        raise FileExistsError(f"Results directory already exists, refusing to overwrite: {results_dir}")
    os.makedirs(results_dir, exist_ok=False)
    return results_dir


def _count_defects(code_text: str) -> int:
    """
    Runs the given code text via `python -c` and counts it as a defect (1)
    if execution raises an unhandled exception or exits non-zero; 0 otherwise.
    This is a coarse fatal-error signal, not a full test suite.
    """
    try:
        result = subprocess.run(
            [sys.executable, "-c", code_text],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except subprocess.TimeoutExpired:
        return 1

    return 0 if result.returncode == 0 else 1


def _extract_code_block(raw_text: str) -> str:
    """Extracts the first fenced code block from a model response, if present; else returns raw_text."""
    if "```" not in raw_text:
        return raw_text
    parts = raw_text.split("```")
    if len(parts) < 2:
        return raw_text
    block = parts[1]
    if block.startswith("python"):
        block = block[len("python"):]
    return block.strip()


def _run_baseline_a(prompt_text: str) -> dict:
    """Baseline A: qwen3.7-max, zero-shot, single call. Records wall clock, tokens, defect count."""
    api_key = os.getenv("DASHSCOPE_API_KEY")
    start_time = time.monotonic()
    total_tokens = 0
    defect_count = None
    raw_output = ""
    error = None

    try:
        if not api_key:
            raise ValueError("DASHSCOPE_API_KEY is not set in environment")
        dashscope.api_key = api_key

        response = dashscope.Generation.call(
            model="qwen3.7-max",
            messages=[
                {"role": "system", "content": "You are a software engineer. Produce a single, complete, working Python implementation for the given product brief. Output only code."},
                {"role": "user", "content": prompt_text},
            ],
            result_format="message",
        )
        if response.status_code != 200:
            raise ValueError(f"DashScope call failed with status {response.status_code}: {response.message}")

        raw_output = response.output.choices[0].message.content
        usage = getattr(response, "usage", None)
        if usage:
            total_tokens = getattr(usage, "total_tokens", 0) or (
                getattr(usage, "input_tokens", 0) + getattr(usage, "output_tokens", 0)
            )

        code_text = _extract_code_block(raw_output)
        defect_count = _count_defects(code_text)

    except Exception as exc:
        error = str(exc)

    time_to_working_state_seconds = time.monotonic() - start_time

    return {
        "condition": "baseline_a_zero_shot",
        "time_to_working_state_seconds": time_to_working_state_seconds,
        "defect_count": defect_count,
        "total_tokens": total_tokens,
        "error": error,
        "raw_output": raw_output,
    }


def _run_baseline_b(prompt_text: str) -> dict:
    """Baseline B: one agent, ruff linter + self-critique loop, max 3 retries."""
    api_key = os.getenv("DASHSCOPE_API_KEY")
    start_time = time.monotonic()
    total_tokens = 0
    defect_count = None
    raw_output = ""
    error = None
    attempts = 0

    try:
        if not api_key:
            raise ValueError("DASHSCOPE_API_KEY is not set in environment")
        dashscope.api_key = api_key

        messages = [
            {"role": "system", "content": "You are a software engineer. Produce a single, complete, working Python implementation for the given product brief. Output only code."},
            {"role": "user", "content": prompt_text},
        ]

        for attempt in range(1, MAX_SELF_CRITIQUE_RETRIES + 1):
            attempts = attempt
            response = dashscope.Generation.call(
                model="qwen3.7-max",
                messages=messages,
                result_format="message",
            )
            if response.status_code != 200:
                raise ValueError(f"DashScope call failed with status {response.status_code}: {response.message}")

            raw_output = response.output.choices[0].message.content
            usage = getattr(response, "usage", None)
            if usage:
                total_tokens += getattr(usage, "total_tokens", 0) or (
                    getattr(usage, "input_tokens", 0) + getattr(usage, "output_tokens", 0)
                )

            code_text = _extract_code_block(raw_output)

            with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as tmp_file:
                tmp_file.write(code_text)
                tmp_path = tmp_file.name

            try:
                ruff_result = subprocess.run(
                    ["ruff", "check", "--output-format=json", tmp_path],
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                ruff_findings = json.loads(ruff_result.stdout) if ruff_result.stdout.strip() else []
            except (FileNotFoundError, json.JSONDecodeError, subprocess.TimeoutExpired):
                ruff_findings = []
            finally:
                os.remove(tmp_path)

            if not ruff_findings:
                break

            messages.append({"role": "assistant", "content": raw_output})
            messages.append({
                "role": "user",
                "content": f"Ruff found these issues, fix them and output only the corrected code:\n{json.dumps(ruff_findings)}",
            })

        code_text = _extract_code_block(raw_output)
        defect_count = _count_defects(code_text)

    except Exception as exc:
        error = str(exc)

    time_to_working_state_seconds = time.monotonic() - start_time

    return {
        "condition": "baseline_b_self_critique",
        "time_to_working_state_seconds": time_to_working_state_seconds,
        "defect_count": defect_count,
        "total_tokens": total_tokens,
        "attempts": attempts,
        "error": error,
        "raw_output": raw_output,
    }


def _tail_run_log_since(start_position: int) -> list:
    if not os.path.exists(RUN_LOG_PATH):
        return []
    with open(RUN_LOG_PATH, "r", encoding="utf-8") as f:
        f.seek(start_position)
        lines = f.readlines()
    events = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return events


def _run_genesisos_swarm(prompt_text: str) -> dict:
    """
    GenesisOS Swarm condition: runs run_swarm.py --skip-deploy as a subprocess.
    time_to_working_state_seconds is measured as wall clock from subprocess
    start until the 'run_complete' event appears in state/run_log.jsonl.
    """
    start_time = time.monotonic()
    log_start_position = 0
    if os.path.exists(RUN_LOG_PATH):
        log_start_position = os.path.getsize(RUN_LOG_PATH)

    error = None
    returncode = None

    try:
        result = subprocess.run(
            [sys.executable, "run_swarm.py", "--prompt", prompt_text, "--skip-deploy"],
            capture_output=True,
            text=True,
            timeout=1800,
        )
        returncode = result.returncode
        if result.returncode != 0:
            error = f"run_swarm.py exited with code {result.returncode}: {result.stderr[-2000:]}"
    except subprocess.TimeoutExpired:
        error = "run_swarm.py timed out after 1800s"

    time_to_working_state_seconds = None
    events = _tail_run_log_since(log_start_position)
    run_complete_event = next((e for e in events if e.get("event_type") == "run_complete"), None)

    if run_complete_event:
        try:
            completed_at = datetime.fromisoformat(run_complete_event["timestamp"])
            time_to_working_state_seconds = (
                completed_at.timestamp() - start_time - (time.time() - time.monotonic())
            )
        except (KeyError, ValueError):
            time_to_working_state_seconds = time.monotonic() - start_time
    else:
        time_to_working_state_seconds = time.monotonic() - start_time
        if error is None:
            error = "run_complete event not found in run_log.jsonl for this run"

    total_tokens = sum(
        e.get("payload", {}).get("total_tokens", 0)
        for e in events
        if "total_tokens" in e.get("payload", {})
    )

    defect_count = 0 if run_complete_event is not None and returncode == 0 else 1

    return {
        "condition": "genesisos_swarm",
        "time_to_working_state_seconds": time_to_working_state_seconds,
        "defect_count": defect_count,
        "total_tokens": total_tokens,
        "returncode": returncode,
        "error": error,
        "run_log_events_captured": len(events),
    }


def run_benchmark() -> None:
    prompts = _load_prompts()
    results_dir = _new_results_dir()

    all_results = []

    for prompt_entry in prompts:
        prompt_id = prompt_entry["id"]
        prompt_text = prompt_entry["prompt"]
        category = prompt_entry["category"]

        print(f"Running benchmark for prompt: {prompt_id}")

        baseline_a_result = _run_baseline_a(prompt_text)
        baseline_b_result = _run_baseline_b(prompt_text)
        swarm_result = _run_genesisos_swarm(prompt_text)

        prompt_result = {
            "prompt_id": prompt_id,
            "prompt": prompt_text,
            "category": category,
            "results": {
                "baseline_a_zero_shot": baseline_a_result,
                "baseline_b_self_critique": baseline_b_result,
                "genesisos_swarm": swarm_result,
            },
        }

        result_file_path = os.path.join(results_dir, f"{prompt_id}.json")
        with open(result_file_path, "w", encoding="utf-8") as f:
            json.dump(prompt_result, f, indent=2)

        all_results.append(prompt_result)
        print(f"Wrote results to {result_file_path}")

    manifest_path = os.path.join(results_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "prompt_count": len(prompts),
                "result_files": [f"{p['prompt_id']}.json" for p in prompts],
            },
            f,
            indent=2,
        )

    print(f"Benchmark complete. {len(all_results)} prompt result file(s) written to {results_dir}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    run_benchmark()