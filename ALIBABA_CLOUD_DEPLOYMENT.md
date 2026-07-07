# Alibaba Cloud Deployment — GenesisOS

This document describes exactly what GenesisOS's deployment path does and
does not automate. It is a factual reference, not marketing copy. Every claim
here matches the actual behavior implemented in `deploy_ecs.py` and
`docker-compose.yml`.

## 1. Human-Provisioned Prerequisites (NOT automated by agents)

The following must exist and be configured **before** any GenesisOS deploy
run, by a human operator, outside of this codebase:

- **ECS instance**: A running Alibaba Cloud ECS instance, reachable at the
  host configured in `ALIBABA_CLOUD_ECS_HOST`.
- **VPC**: The Virtual Private Cloud the ECS instance lives in.
- **Security groups**: Inbound/outbound rules permitting SSH (port 22) from
  wherever `run_swarm.py` / `deploy_ecs.py` executes, and permitting the
  application's health check endpoint and Nginx port to be reachable as
  required by the deployment.
- **SSH key**: A private key file present at the path configured in
  `ALIBABA_CLOUD_ECS_SSH_KEY_PATH`, with its corresponding public key already
  installed on the ECS instance.
- **Docker**: Installed and configured on the ECS instance, running the
  application as a systemd-managed service named `docker`.
- **Nginx**: Installed and configured on the ECS instance, running as a
  systemd-managed service named `nginx`, fronting the application.

No agent in GenesisOS creates, configures, or provisions any of the above.
No Terraform, Alibaba Cloud resource-creation API calls, or infrastructure
bootstrapping happen anywhere in this codebase.

## 2. What `deploy_ecs.py` Does Autonomously

Given the prerequisites above already exist, `deploy_ecs.py`'s `deploy()`
function performs exactly these four steps, in order, on every run:

1. **Health-check the Alibaba Cloud MCP client** — verifies
   `ALIBABA_CLOUD_ACCESS_KEY_ID` / `ALIBABA_CLOUD_ACCESS_KEY_SECRET` are
   present via `alibaba_cloud_mcp_client.health_check()`. Raises
   `DeploymentFailure("health_check")` if this fails.
2. **SSH in and `git pull`** — connects to `ALIBABA_CLOUD_ECS_HOST` using
   `ALIBABA_CLOUD_ECS_SSH_KEY_PATH` and runs `git pull` against the target
   repo in the application directory on the instance.
3. **Restart services** — runs `sudo systemctl restart docker` and
   `sudo systemctl restart nginx` over the same SSH connection.
4. **Poll the health check endpoint** — repeatedly requests the application's
   health URL until it returns HTTP 200 or `HEALTH_CHECK_TIMEOUT_SECONDS`
   elapses, whichever comes first.

Nothing beyond these four steps happens. `deploy_ecs.py` does not build
Docker images, does not manage DNS, does not provision load balancers, and
does not modify security groups.

## 3. Exact Terminal Commands

```bash
# Ensure .env is populated (see .env.example) with:
#   ALIBABA_CLOUD_ACCESS_KEY_ID, ALIBABA_CLOUD_ACCESS_KEY_SECRET,
#   ALIBABA_CLOUD_ECS_HOST, ALIBABA_CLOUD_ECS_SSH_KEY_PATH,
#   HEALTH_CHECK_TIMEOUT_SECONDS

pip install -r requirements.txt

# Full pipeline, including deployment to the pre-provisioned ECS instance:
python run_swarm.py --prompt "your one-sentence product brief here"

# To exercise only the deployment step against an already-built app:
python -c "import asyncio; from deploy_ecs import deploy; asyncio.run(deploy('git@github.com:org/repo.git', 'https://your-app-health-url/health'))"
```

## 4. Terminal Recording

_Placeholder — to be filled in with a link to a recorded terminal session of
a real deploy run once one has been executed and captured._

`[TERMINAL RECORDING LINK TO BE ADDED HERE]`

## 5. Fallback: `docker-compose`

`run_swarm.py` invokes the `docker-compose` fallback in exactly two
circumstances, both implemented in `run_swarm.py`'s orchestration logic:

- **MCP health check failure**: if `alibaba_cloud_mcp_client.health_check()`
  raises `AlibabaCloudMCPError` during the pre-flight MCP health checks
  (step 1 of the orchestrator), before any deployment is attempted.
- **Deployment failure**: if `deploy_ecs.deploy()` raises
  `DeploymentFailure` at any of its four steps (`health_check`, `git_pull`,
  `service_restart`, `health_check_poll`).

In either case, `run_swarm.py` logs the failure (`mcp_health_failed` or
`deploy_failed`, with the specific failing step), then runs
`docker-compose up -d` as a subprocess and logs `fallback_invoked`. This
fallback is local only — it starts the `app` and `nginx` services defined in
`docker-compose.yml` on the machine `run_swarm.py` is executing on. It is
not a substitute for a working ECS deployment; it exists so a run does not
end in total failure when the primary deployment path cannot complete.