# ATLAS Service — Linux ARM64 Deployment (§8)

Reproducible deployment preparation for the ATLAS computational service on Linux
ARM64 (aarch64). **Do NOT deploy to the C-Engine OCI instance or provision paid
infrastructure without authorization.** External execution budget: **$0.00**.

> **Maturity (honest):** this is **deployment preparation**, built and tested on
> Apple Silicon (macOS). **Actual Linux ARM64 execution is UNVERIFIED** on this
> host — no authorized Linux ARM64 runner was available. Metal is macOS-only and
> is target-gated out of the Cargo graph on Linux, so the Linux build is a clean
> CPU build (native Rust statevector + Rayon, density-matrix, MPS). Framework
> backends are optional via the Python bridge.

## 1. Build (arm64)
```bash
# Container (recommended, reproducible — uses --locked against Cargo.lock):
docker buildx build --platform linux/arm64 -t atlas-service:local -f deploy/Dockerfile .

# Or cross-compile the binary directly (needs the aarch64 gnu toolchain):
rustup target add aarch64-unknown-linux-gnu
cargo build --release -p atlas-service --target aarch64-unknown-linux-gnu --locked
# → target/aarch64-unknown-linux-gnu/release/atlas-serve
```
Lockfile: the repo-root `Cargo.lock` pins all dependency versions (`--locked`).

## 2. Install (bare-metal / VM)
```bash
sudo useradd --system --create-home --uid 10001 atlas || true
sudo install -m0755 atlas-serve /usr/local/bin/atlas-serve
sudo mkdir -p /var/lib/atlas /etc/atlas
sudo install -m0600 deploy/atlas-service.env.example /etc/atlas/atlas-service.env   # then edit the token
sudo install -m0644 deploy/atlas-service.service /etc/systemd/system/atlas-service.service
sudo chown -R atlas:atlas /var/lib/atlas
sudo systemctl daemon-reload && sudo systemctl enable --now atlas-service
```

## 3. Health check
```bash
curl -fsS http://127.0.0.1:8099/api/v1/health
# {"external_cost_budget_usd":0.0,"status":"ok","zero_cost_policy":"fail_closed"}
```
The container `HEALTHCHECK` and the systemd unit both expect `/api/v1/health` to return 200.

## 4. Resource limits & logging
- systemd: `MemoryMax=2G`, `CPUQuota=200%`, `TasksMax=256`, `LimitNOFILE=8192` (tune per host).
- Service-level admission: `ATLAS_MAX_CONCURRENCY`, `ATLAS_MAX_QUEUE` (queue-full → HTTP-level REJECTED).
- Logs: structured to journald (`journalctl -u atlas-service`); `SyslogIdentifier=atlas-service`.

## 5. Security
- The binary **refuses to bind a non-loopback interface without `ATLAS_API_TOKEN`**. For a public bind, set a long random token AND front with an authenticating gateway (never expose workers directly).
- Tokens compared in constant time; CORS is an explicit allowlist (`ATLAS_CORS_ORIGINS`); WebSocket auth uses single-use tickets.
- systemd hardening: `NoNewPrivileges`, `ProtectSystem=strict`, `PrivateTmp`, `ProtectHome`, restricted address families. No brokerage credentials are ever passed to ATLAS.

## 6. Persistent storage
- The **service** run store + idempotency map are in-memory (process lifetime) — the service is horizontally stateless; restart loses in-flight run metadata (clients reconcile via the durable client registry).
- **Durable job state** lives in the *client* `atlas_client.JobRegistry` SQLite file (e.g. `/var/lib/cengine/atlas_jobs.sqlite`) — back this up; it is the authoritative request/result/evidence record. (Exactly-once is NOT guaranteed by the client alone; the system is at-least-once with content-keyed idempotent de-duplication.)

## 7. Rollback
- Container: keep the previous image tag; `docker stop && docker run` the prior tag. Immutable images → deterministic rollback.
- Bare-metal: keep the previous binary as `/usr/local/bin/atlas-serve.prev`; to roll back `sudo cp /usr/local/bin/atlas-serve.prev /usr/local/bin/atlas-serve && sudo systemctl restart atlas-service`. No schema migrations (in-memory service), so rollback is safe.
- Health-gate deploys: promote only after `/api/v1/health` returns 200 and `/api/v1/version` reports the expected commit.
