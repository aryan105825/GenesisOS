# GenesisOS

**GenesisOS turns a one-sentence product brief into a working, deployed application through genuine multi-agent negotiation — not a scripted pipeline.**

Five agents run in sequence and loop, each with a distinct, opposing incentive: one is rewarded for speed, one is rewarded for catching defects, and a deterministic (non-AI) arbitration script decides who wins each round. A human sits in the loop at the architecture stage. The result is committed, packaged with generated marketing assets, and deployed to a real server.

---

## Table of Contents

- [How It Works](#how-it-works)
- [Repo Structure](#repo-structure)
- [Prerequisites](#prerequisites)
- [Setup](#setup)
- [LLM Providers (DashScope + Claude Backup)](#llm-providers-dashscope--claude-backup)
- [Running GenesisOS](#running-genesisos)
- [Human Approval Gate](#human-approval-gate)
- [Deployment](#deployment)
- [Evaluation / Benchmarking](#evaluation--benchmarking)
- [State & Logs](#state--logs)
- [Known Limitations](#known-limitations)

---

## How It Works

```
 one-sentence prompt
        │
        ▼
 ┌──────────────┐   JSON spec    ┌──────────────────┐
 │  Architect   │───────────────▶│  Human Approval   │
 │ (qwen3.7-max)│                │   (CLI/Discord)   │
 └──────────────┘                └────────┬──────────┘
                                           │ approved
                                           ▼
                  ┌────────────────────────────────────────┐
                  │         Build & Arbitration Loop         │
                  │           (max 5 iterations)             │
                  │                                          │
                  │  Feature Engineer ──▶ Security/QA Agent  │
                  │  (qwen3.6-flash,       (qwen3-omni +      │
                  │   optimized for         ruff, optimized   │
                  │   velocity)             for zero defects) │
                  │         │                     │           │
                  │         └──────┬──────────────┘           │
                  │                ▼                          │
                  │      Arbitration (deterministic,          │
                  │      NO LLM — weighted score)              │
                  │                │                          │
                  │       commit ◀─┴─▶ escalate_to_pm          │
                  │                        │                  │
                  │                        ▼                  │
                  │              Product Manager               │
                  │        (cuts one feature/constraint,        │
                  │         sends back into the loop)           │
                  └────────────────────────────────────────┘
                                           │ committed build
                                           ▼
                              ┌────────────────────────┐
                              │       Showrunner         │
                              │  (logo, hero image,      │
                              │   promo video — never     │
                              │   blocks the pipeline)    │
                              └───────────┬────────────┘
                                          ▼
                              ┌────────────────────────┐
                              │      DevOps / Deploy     │
                              │ GitHub MCP → Alibaba      │
                              │ Cloud MCP → SSH → ECS →   │
                              │ health check              │
                              │ (docker-compose fallback) │
                              └────────────────────────┘
```

### The Agents

| Agent | Model | Incentive | Role |
|---|---|---|---|
| **Architect** | `qwen3.7-max` | Precision | Decomposes the prompt into a typed Architecture Spec JSON. Blocks on human approval. |
| **Feature Engineer** | `qwen3.6-flash` | **Velocity** — explicitly rewarded for shipping fast, not for perfect code | Implements the spec as a unified diff + commit message. |
| **Security/QA Agent** | `qwen3-omni` + ruff | **Zero defects** — explicitly rewarded for catching problems, not for approving PRs | Lints code, screenshots the build via Playwright, flags visual/security/spec defects, blocks on any critical/high finding. |
| **Arbitration** | `arbitration/score_fix.py` — **no LLM, pure deterministic script** | N/A | Weighs code complexity delta, lint severity, and latency overage into one score. `commit` if below threshold, else `escalate_to_pm`. |
| **Product Manager** | `qwen3.7-max` | Convergence | Invoked only on escalation. Cuts exactly one non-essential feature or relaxes one constraint to unblock the deadlock. Never loops within a cycle. |
| **Showrunner** | `wan2.7-image-pro`, `happyhorse` | N/A | Runs after a stable build. Generates logo, hero image, promo video. Failures never block deployment. |
| **DevOps** | `deploy_ecs.py` | N/A | SSH into a **pre-provisioned** ECS instance, `git pull`, restart Docker/Nginx, poll health check. Falls back to local `docker-compose` on failure. |

The Engineer/QA/Arbitration/PM loop runs for a **maximum of 5 iterations** before the run aborts with `loop_cap_reached`.

---

## Repo Structure

```
genesisos/
├── agents/
│   ├── prompts/                 # plain-text system prompts, never inlined in Python
│   │   ├── architect.txt
│   │   ├── engineer.txt
│   │   ├── qa_agent.txt
│   │   ├── product_manager.txt
│   │   └── showrunner.txt
│   ├── llm_client.py             # provider-agnostic LLM call shim (DashScope / Anthropic)
│   ├── architect.py
│   ├── engineer.py
│   ├── qa_agent.py
│   ├── product_manager.py
│   └── showrunner.py
├── arbitration/
│   ├── score_fix.py               # deterministic commit/escalate decision — NO LLM calls
│   └── config.yaml                # single source of truth for scoring weights
├── mcp/
│   ├── github_mcp_client.py
│   ├── alibaba_cloud_mcp_client.py
│   └── playwright_mcp_client.py
├── evaluation/
│   ├── run_benchmark.py           # GenesisOS vs. two simpler baselines
│   ├── prompts.yaml                # canonical benchmark prompts
│   └── results/                    # timestamped, never overwritten
├── docs/
│   └── architecture-diagram.png
├── state/
│   ├── specs/                      # Architecture Specs, versioned per spec_id
│   ├── escalations/                # completed PM escalation records
│   ├── screenshots/
│   ├── run_log.jsonl                # append-only structured event log for every run
│   └── showrunner_assets.json
├── deploy_ecs.py
├── run_swarm.py                    # orchestrator + all Pydantic v2 data models
├── docker-compose.yml               # LOCAL FALLBACK ONLY
├── ALIBABA_CLOUD_DEPLOYMENT.md
├── requirements.txt
├── .env.example
├── LICENSE
└── README.md
```

No files live outside this structure — no `config.py`, no `models.py`. All Pydantic models are defined once, in `run_swarm.py`, and imported from there.

---

## Prerequisites

- Python 3.11
- A DashScope API key (primary) and/or an Anthropic API key (backup) — see [LLM Providers](#llm-providers-dashscope--claude-backup)
- `ruff` installed and on `PATH` (used as a subprocess linter by the QA agent, not via MCP)
- A GitHub personal access token with `repo` scope
- For real deployment only: a **pre-provisioned** Alibaba Cloud ECS instance, VPC, security groups, an installed SSH key, and Docker + Nginx already running on that instance. GenesisOS does not provision any infrastructure — see [`ALIBABA_CLOUD_DEPLOYMENT.md`](./ALIBABA_CLOUD_DEPLOYMENT.md).
- Optional: a running local Playwright MCP server at `http://localhost:3000` for QA screenshot analysis. If unreachable, QA falls back to lint-only findings automatically.
- Optional: Docker + Docker Compose, for the local fallback path.

---

## Setup

```bash
git clone <your-repo-url> genesisos
cd genesisos

python3.11 -m venv .venv
source .venv/bin/activate     # or .venv\Scripts\activate on Windows

pip install -r requirements.txt

# dev tools (commented in requirements.txt — install manually if needed)
pip install pytest ruff black

cp .env.example .env
# now edit .env with your real keys and settings — never commit this file
```

### `.env` reference

| Variable | Required | Purpose |
|---|---|---|
| `LLM_PROVIDER` | Yes | `dashscope` or `anthropic` — selects the default provider for all agents |
| `DASHSCOPE_API_KEY` | If using DashScope | Auth for Qwen/Wan/HappyHorse models |
| `ANTHROPIC_API_KEY` | If using Claude backup | Auth for Claude models |
| `GITHUB_TOKEN` | Yes | GitHub MCP client auth (repo scope) |
| `ALIBABA_CLOUD_ACCESS_KEY_ID` / `_SECRET` | For real deploy | Alibaba Cloud CLI MCP auth |
| `ALIBABA_CLOUD_ECS_HOST` | For real deploy | Target ECS host |
| `ALIBABA_CLOUD_ECS_SSH_KEY_PATH` | For real deploy | Private key path for SSH into ECS |
| `APPROVAL_GATE_MODE` | Yes | `cli` or `discord` |
| `DISCORD_WEBHOOK_URL` | If `APPROVAL_GATE_MODE=discord` | Where approval requests are posted |
| `HEALTH_CHECK_TIMEOUT_SECONDS` | Yes (default `30`) | Post-deploy health check timeout |
| `LATENCY_BUDGET_MS` | Yes (default `2000`) | Must match `arbitration/config.yaml`'s `latency_budget_ms` |

---

## LLM Providers (DashScope + Claude Backup)

GenesisOS is provider-agnostic at the call site. Every agent routes its LLM calls through `agents/llm_client.py`, which reads `LLM_PROVIDER` from `.env` and dispatches to either DashScope or Anthropic. Nothing else in an agent file needs to change to switch providers.

```python
# agents/llm_client.py (shim, not per-agent code)
from agents.llm_client import call_llm

response_text = call_llm(
    system_prompt=system_prompt,
    user_message=user_message,
    task="architect",   # used to select the right model per provider
)
```

### Model mapping

| Task | DashScope (primary) | Anthropic (backup) |
|---|---|---|
| Architect | `qwen3.7-max` | `claude-sonnet-5` |
| Feature Engineer | `qwen3.6-flash` | `claude-haiku-4-5` |
| Security/QA (text + vision) | `qwen3-omni` | `claude-sonnet-5` (vision-capable) |
| Product Manager | `qwen3.7-max` | `claude-sonnet-5` |
| Showrunner (image/video) | `wan2.7-image-pro`, `happyhorse` | **no fallback** — Claude does not generate images or video |

### Important caveat

The Showrunner agent has **no Claude equivalent**. If `LLM_PROVIDER=anthropic`, Showrunner still requires a valid `DASHSCOPE_API_KEY` to generate assets, or it will fail gracefully (`showrunner_failed` logged, empty asset list written, pipeline continues — this never blocks deployment).

### Switching providers

```bash
# in .env
LLM_PROVIDER=dashscope   # default, full functionality including Showrunner
# or
LLM_PROVIDER=anthropic   # Architect/Engineer/QA/PM run on Claude; Showrunner still needs DASHSCOPE_API_KEY
```

You can also set `LLM_PROVIDER` per invocation:

```bash
LLM_PROVIDER=anthropic python run_swarm.py --prompt "habit tracker with streaks"
```

### Output format note

Claude models occasionally wrap structured JSON output in markdown code fences even when instructed not to. `agents/llm_client.py` strips leading/trailing ` ``` ` and an optional `json` language tag before returning text, so downstream `json.loads()` calls in each agent don't need provider-specific parsing logic.

---

## Running GenesisOS

```bash
# Full pipeline: architect → build loop → showrunner → deploy to ECS
python run_swarm.py --prompt "CRM tool for freelancers"

# Skip deployment (build + assets only, useful for local demos)
python run_swarm.py --prompt "daily habit tracker with streaks" --skip-deploy

# Fully local, no external deploy target required at all
python run_swarm.py --prompt "SaaS dashboard for real estate arbitrage in Dubai" --local-only
```

### What to expect

1. MCP health checks run first (`github`, `playwright`, `alibaba_cloud`). If the Alibaba Cloud check fails, GenesisOS logs it and invokes the `docker-compose` fallback rather than swallowing the error.
2. The Architect proposes a spec and **blocks** — you'll be prompted in your terminal (or via Discord) to `APPROVE`, `REJECT`, or type a constraint to add. Rejection aborts the run cleanly; nothing downstream ever executes.
3. The Engineer/QA/Arbitration loop runs, printing progress for each iteration, up to 5 times.
4. Showrunner generates assets (best-effort).
5. Unless `--skip-deploy`/`--local-only`, deployment runs against your configured ECS host, or falls back to local `docker-compose`.
6. A final `run_complete` event is logged with the outcome.

---

## Human Approval Gate

Set via `APPROVAL_GATE_MODE`:

- **`cli`** — the spec JSON prints to your terminal; you respond with `APPROVE`, `REJECT`, or free-text to append as a new constraint (loops back to re-display the updated spec).
- **`discord`** — the spec is posted to `DISCORD_WEBHOOK_URL`; GenesisOS polls for a response written by an external Discord listener and proceeds identically to the CLI path once a decision arrives.

The gate is a hard block — nothing downstream of the Architect runs until a decision is made.

---

## Deployment

Deployment logic lives entirely in `deploy_ecs.py` and is intentionally narrow. It assumes the ECS instance, VPC, security groups, SSH key, Docker, and Nginx are **already provisioned by a human** — this script does not create any cloud infrastructure. It only:

1. Health-checks Alibaba Cloud credentials.
2. SSHes in and runs `git pull`.
3. Restarts the `docker` and `nginx` systemd services.
4. Polls the app's health endpoint until it returns `200` or `HEALTH_CHECK_TIMEOUT_SECONDS` elapses.

Full details, exact commands, and the fallback trigger conditions are documented in [`ALIBABA_CLOUD_DEPLOYMENT.md`](./ALIBABA_CLOUD_DEPLOYMENT.md).

If any deploy step fails, GenesisOS logs `deploy_failed` with the specific failing step and falls back to:

```bash
docker-compose up -d
```

which is **local only** and exists so a run doesn't end in total failure — it is never the primary deployment path.

---

## Evaluation / Benchmarking

`evaluation/run_benchmark.py` runs the three canonical prompts in `evaluation/prompts.yaml` through three conditions and writes raw, timestamped results (never overwriting prior runs):

1. **Baseline A** — a single zero-shot call to a flagship model.
2. **Baseline B** — one agent with a ruff-lint + self-critique loop, max 3 retries.
3. **GenesisOS Swarm** — the full pipeline via `run_swarm.py --skip-deploy`.

Recorded per run: `time_to_working_state_seconds`, `defect_count` (measured by actually executing the output), `total_tokens`. No summary is printed without the corresponding per-run JSON file on disk, and no numbers are fabricated — everything is either measured wall-clock time or read back from API usage fields / `run_log.jsonl`.

```bash
python evaluation/run_benchmark.py
```

Results land in `evaluation/results/{timestamp}/`.

---

## State & Logs

- `state/run_log.jsonl` — append-only, one JSON object per line, every state transition in every run (`spec_created`, `spec_approved`, `pr_opened`, `qa_finding`, `arbitration_scored`, `pm_escalation`, `showrunner_complete`, `deploy_failed`, `run_complete`, etc.).
- `state/specs/{spec_id}.json` — the current Architecture Spec, versioned.
- `state/escalations/{pr_id}.json` — completed Product Manager interventions.
- `state/showrunner_assets.json` — generated asset paths and statuses.

These are your primary tools for understanding *why* the swarm made a given decision after the fact.

---

## Known Limitations

- Showrunner (image/video generation) has no Claude/Anthropic fallback.
- The arbitration script's weights in `arbitration/config.yaml` are the single source of truth — do not hardcode scoring weights anywhere else in the codebase.
- Deployment assumes pre-provisioned infrastructure; GenesisOS will not create an ECS instance, VPC, or security group for you.
- The build loop has a hard cap of 5 iterations; a run that cannot converge within that cap aborts rather than looping indefinitely.
