# ATLAS → C-Engine Integration Handoff

For the C-Engine development session to consume ATLAS **without modifying ATLAS internals**. ATLAS is a domain-independent mathematical/scientific compute service; C-Engine owns all financial semantics, prediction, orchestration, and execution.

**ATLAS references:** repo `/Users/blkpvnthr/Desktop/ATLAS`; checkpoint `atlas-cengine-interoperability-checkpoint @ a94b09d`; durable registry commit `28e2a99`; machine-readable contract `docs/atlas-openapi.yaml` (OpenAPI 3.1).

## 1. Startup
```bash
# Build (Rust 1.100.1 via rustup; source env first)
. "$HOME/.cargo/env"
cd /Users/blkpvnthr/Desktop/ATLAS
cargo build --release -p atlas-service          # binary: target/release/atlas-serve

# Run (loopback dev; sensitive endpoints require *some* bearer)
ATLAS_BIND=127.0.0.1:8099 ./target/release/atlas-serve
```
Environment:
| Var | Default | Meaning |
|-----|---------|---------|
| `ATLAS_BIND` | `127.0.0.1:8099` | bind address; non-loopback bind is **refused without** `ATLAS_API_TOKEN` |
| `ATLAS_API_TOKEN` | *(unset)* | shared bearer; exact constant-time match required when set |
| `ATLAS_CORS_ORIGINS` | localhost:5173 | comma-separated allowed origins |
| `ATLAS_MAX_CONCURRENCY` | 4 | concurrent runs |
| `ATLAS_MAX_QUEUE` | 64 | queued runs before REJECTED |

## 2. Dependencies
- **Engine:** Rust 1.100.1. No external services. `cargo build --release -p atlas-service`.
- **Framework backends (optional):** Python 3.11.8 venv at `.venv/` with the `python/atlas_bridge` deps (`python/requirements.lock.txt`); set `ATLAS_BRIDGE_PYTHON` + `ATLAS_BRIDGE_DIR`. Native `rust.statevector` always works without Python.
- **Python client:** `python/atlas_client` is **stdlib-only** — no install; add `/Users/blkpvnthr/Desktop/ATLAS/python` to `PYTHONPATH` (or set `ATLAS_PYTHON`).

## 3. API
Full spec: `docs/atlas-openapi.yaml`. Base `http://127.0.0.1:8099/api/v1`.
- **Public:** `GET /health /version /algorithms /backends /hardware /representations /claims /optimize/capabilities`.
- **Authed (bearer):** `GET /telemetry /runs /runs/{id}`, `POST /ws-ticket /experiments /experiments/validate /optimize /runs/{id}/cancel`, `WS /runs/{id}/events`.
- **Auth:** `Authorization: Bearer <token>`. Loopback dev (no token set) accepts any present bearer. WebSocket uses a single-use ticket from `POST /ws-ticket` (preferred) or `?token=` in loopback dev only.

## 4. Workload families & schemas
- **Quantum experiments** (`POST /experiments`): `ghz`, `qft`, `qaoa`, `vqe`, `grover` (n=2), `custom`. Representations: `exact_statevector`, `complex32`, `metal_gpu`, `density_matrix`, `mps`. Returns per-layer Q-sphere telemetry, verification, evidence hash.
- **Generic optimization** (`POST /optimize`): objectives `feature_selection`, `qubo`, `expert_weight`, `registered` (synthetic positive controls). Algorithms `exact`/`greedy`/`simulated_annealing`/`qaoa`. See `OptimizationRequest` in the OpenAPI.

## 5. Python client + JobRegistry (recommended seam)
```python
import sys; sys.path.insert(0, "/Users/blkpvnthr/Desktop/ATLAS/python")
from atlas_client import AtlasConnector, JobRegistry, OptimizationJob, RunState

reg = JobRegistry("/var/cengine/atlas_jobs.sqlite", connector=AtlasConnector("http://127.0.0.1:8099"))

job = OptimizationJob(
    research_job_id="cengine-fs-001",
    experiment_id="E56",
    workload="feature_selection",
    objective={"type": "feature_selection",
               "relevance": relevance_from_train_only,     # C-Engine computes these
               "redundancy": redundancy_from_train_only,
               "cardinality": 8, "lambda_cardinality": 50.0},
    dataset_fingerprint=dataset_sha,
    permitted_algorithms=["exact"],                          # or ["qaoa"] to compare
    train_boundary={"train": [0, n_tr], "validation": [n_tr, n]},
    reproducibility={"seed": 7},
)
result = reg.submit(job)                 # idempotent, durable, waits to terminal
assert result.state == RunState.COMPLETED.value
selected = result.candidate_solution     # feature indices; cost_usd == 0.0
```
- **Cancellation:** `AtlasConnector(...).cancel(run_id)` (cooperative; checked between layers/stages).
- **Restart recovery:** a fresh `JobRegistry` over the same SQLite file reads terminal state; `reg.recover()` re-polls any non-terminal jobs against the service.
- **Evidence:** `reg.verify_evidence(research_job_id)` confirms a non-empty content hash; the full `evidence_hash` is in `result.evidence_hash` and the run record.

## 6. Error & fallback semantics
- `REJECTED` — local fail-closed (physical/paid request, missing train boundary) or server admission (invalid request); **never submitted**.
- `BLOCKED` — ATLAS service unreachable; **no fabricated result** (fall back to C-Engine local QUBO).
- `FAILED` — execution/verification error (structured error in the record).
- Nonzero `external_spend_usd` → HTTP 400 `nonzero_budget`.
- A framework backend requested but unavailable → **explicit error**, never a silent native substitution; `requested`/`selected`/`executing` backend identities are always recorded.

## 7. Zero-cost enforcement
External budget is **$0.00**, fail-closed, enforced at the client (`OptimizationJob.validate()`), the HTTP edge (`/optimize` rejects nonzero budget), and the engine policy (only local simulators authorized; Braket/D-Wave/physical disabled). ATLAS cannot authorize an order (`allow_physical=False`, no brokerage credentials).

## 8. E56 reproduction (positive control)
```bash
. "$HOME/.cargo/env"; cd /Users/blkpvnthr/Desktop/ATLAS
ATLAS_BIND=127.0.0.1:8099 ./target/release/atlas-serve &   # engine
cd python && python3 -m atlas_client.test_jobs             # durable-registry positive control
python3 -m atlas_client.positive_control                   # connector positive control
```
Expected: feature selection returns the known-optimal subset, optimality gap 0, cost $0.00; idempotent re-submit launches no second run; physical/paid jobs REJECTED. C-Engine's full E56 (real M8 `feature_matrix` → relevance → ATLAS selection → forecasting-baseline evaluation) lives in the C-Engine repo and is owned by that session.

## 9. Known limitations
- Framework-through-HTTP, general continuous optimization, multi-objective Pareto, and quantum-kernel / variational service endpoints are **M11 in-progress** — see the M11 report for current maturity.
- **Exactly-once is NOT guaranteed by the client SQLite alone**; the system is at-least-once with content-keyed idempotent de-duplication (server-side idempotency + reconciliation).
- Predictive/economic qualification, STRIX independent verification, and Gold eligibility are **not** ATLAS's to assert — ATLAS reports software/mathematical/numerical correctness only.
- Linux ARM64: deployment-prepared; actual Linux ARM64 execution is unverified on this host.

## 10. Boundaries
ATLAS has no STRIX runtime dependency (generic content-addressed evidence export only; `/claims` reports STRIX status informationally, never calls STRIX). Do not route brokerage credentials to ATLAS. ATLAS modifications are out of scope for the C-Engine session — consume via this API/client only.
