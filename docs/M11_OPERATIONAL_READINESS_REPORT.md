# ATLAS — M11 Operational Readiness Report

**Branch:** `m11-operational-readiness` (off `atlas-cengine-interoperability-checkpoint @ a94b09d`). Host: Apple M5 Max, Rust 1.100.1, Python 3.11.8. Simulation/recommendation only. **External budget $0.00; nothing pushed.** ATLAS remains a **domain-independent** mathematical/scientific compute service — no financial semantics inside ATLAS; C-Engine owns prediction/strategy/execution; STRIX independent (no direct ATLAS→STRIX; verified inert stub + generic evidence export). C-Engine repo untouched (owned by the parallel session).

## 1. Deliverables
| # | Deliverable (§) | Status | Where |
|---|---|---|---|
| 2 | C-Engine integration handoff + OpenAPI 3.1 | **DONE** | `docs/CENGINE_INTEGRATION_HANDOFF.md`, `docs/atlas-openapi.yaml` |
| 3 | No STRIX runtime dependency; generic evidence export | **DONE/VERIFIED** | `atlas-verify` (inert `submit_to_strix`; `EvidencePackage`) |
| 5 | Framework-through-HTTP execution | **OPERATIONAL** | `atlas-service::engine` + `atlas-interop` |
| 6 | General continuous optimization | **OPERATIONAL** | `atlas-optimize::continuous` |
| 6 | Constrained multi-objective + Pareto | **OPERATIONAL** | `atlas-optimize::multi_objective` |
| 6 | Quantum fidelity-kernel endpoint | **OPERATIONAL** | `atlas-service::compute` → `atlas-algorithms::qkernel` |
| 6 | Variational optimization endpoint | **OPERATIONAL** | `atlas-service::compute` → `atlas-algorithms::vqe` |
| 7 | Durable execution semantics | **OPERATIONAL (client) + PARTIAL (service)** | `atlas_client.jobs` + service idempotency |
| 8 | Linux ARM64 deployment package | **PREPARED (exec UNVERIFIED)** | `deploy/` |
| 9 | Observatory event contract extension | **DONE** | `atlas-observatory::event` |

## 2. Capability maturity (6-level)
- **Framework-through-HTTP (§5): OPERATIONAL.** A requested `qiskit.*/cirq.*/pennylane.*` backend executes the final state via the Python bridge (`SubprocessExecutor`); the per-gate Q-sphere layers remain the native f64 reference timeline. `requested`/`selected`/`executing` recorded + fidelity vs native. **No silent native substitution** — bridge-unavailable/framework-error FAILS the run (`framework_unavailable`/`framework_error`); unknown backend rejected. Verified live: `qiskit.aer` GHZ → executing `qiskit.aer`, fidelity 1.0, Verified, $0.00; no-bridge `cirq.simulator` → failed.
- **Continuous optimization (§6): OPERATIONAL.** Multi-restart Nelder–Mead on declared forms (sphere/Rosenbrock/convex quadratic); optimality gap vs known optima. Validated: sphere→0, Rosenbrock→(1,1), quadratic→analytic optimum.
- **Multi-objective (§6): OPERATIONAL.** Exact binary-enumeration **true** Pareto front with normalization + per-objective spread + feasibility (cardinality/at-most). Validated non-dominance + cardinality front. *A Pareto point is a trade-off, not profitable/qualified.*
- **Quantum kernel (§6): OPERATIONAL (sim-only).** Fidelity kernel vs linear/RBF on identical data; PSD + symmetry validated. No predictive-advantage claim.
- **Variational (§6): OPERATIONAL (sim-only).** Generic Pauli-Hamiltonian VQE vs exact ground energy (dense diagonalization reference); verdict from the error. Not a predictive model.
- **Durable semantics (§7): client OPERATIONAL, service PARTIAL.** Client SQLite registry: idempotent, restart-recovery, evidence integrity, fail-closed (verified live). Service: in-memory idempotency dedup + bounded admission (process-lifetime). **At-least-once with content-keyed de-dup — NOT exactly-once** (documented; exhaustive crash/lost-response modes are design-level, not all test-covered).
- **Linux ARM64 (§8): PREPARED, execution UNVERIFIED.** Dockerfile (buildx arm64, `--locked`) + systemd unit (hardening + resource limits) + env example + README. Verified: Metal is **target-gated OUT** of the Linux dep graph (`cargo tree --target aarch64-unknown-linux-gnu` shows no metal/objc; macOS shows `metal v0.29.0`). No authorized Linux ARM64 runner → actual execution not run.
- **Observatory (§9): DONE.** `EventPayload` extended (WorkloadFamily, KernelMatrix, ParetoFront, VariationalConvergence, ContinuousProgress) for generic workloads; serde round-trip tested. GLACIAL repo untouched (classical workloads already render telemetry, not fabricated quantum states).

## 3. Acceptance (§17) — explicit exit statuses
_(workspace: 20 crates)_
- `cargo fmt --all --check` → **0**
- `cargo clippy --workspace --all-targets -- -D warnings` → **0**
- `cargo test --workspace` → **0** — **252 tests passed, 0 failed** (20 crates, incl. 8 live multi-framework bridge tests)
- `atlas-service` integration: **16** tests pass (auth fail-closed/constant-time/WS-ticket, lifecycle→Verified, framework-no-silent-native, zero-cost reject, feature-selection optimal, kernel PSD, variational vs exact, continuous optimum, Pareto front, idempotency dedup, cancel semantics).
- `atlas-optimize`: **18** tests; `atlas-observatory`: event round-trip; `atlas_client`: durable-registry + connector positive controls PASS (live, Python 3.11.8).
- Live framework parity (`qiskit.aer`) verified; brokerage isolation by construction (ATLAS separate process; `allow_physical=False`; no brokerage credentials).

## 4. Reproducibility
```bash
. "$HOME/.cargo/env"; cd /Users/blkpvnthr/Desktop/ATLAS
cargo fmt --all --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace
# Service + framework execution:
ATLAS_BIND=127.0.0.1:8099 ATLAS_BRIDGE_PYTHON=$PWD/.venv/bin/python ATLAS_BRIDGE_DIR=$PWD/python ./target/debug/atlas-serve &
curl -s -XPOST :8099/api/v1/experiments -H 'authorization: Bearer dev' -H 'content-type: application/json' -d '{"algorithm":"ghz","qubits":3,"backend":"qiskit.aer"}'
# Durable client + connector:
cd python && python3 -m atlas_client.test_jobs && python3 -m atlas_client.positive_control
# Linux ARM64 build graph check:
cargo tree --target aarch64-unknown-linux-gnu -p atlas-service | grep -i metal   # (empty)
```

## 5. Remaining blockers / research
1. **Service-side durable persistence** — the run store + idempotency are in-memory (process lifetime); a persistent server-side store (SQLite/Postgres) is needed for exactly-once-ish across service restarts.
2. **Linux ARM64 actual execution** — build graph verified clean; execution unverified (needs an authorized aarch64 Linux runner).
3. **Framework concurrency at scale** — each framework call spawns a subprocess; a persistent-worker pool through the service (reusing `atlas-interop::WorkerPool`) would reduce per-call overhead.
4. **Predictive/economic qualification, STRIX independent verification, Gold eligibility** — not ATLAS's to assert; owned by C-Engine/STRIX/GLACIAL.
5. **C-Engine-side wire-up** — owned by the parallel session; ATLAS exposes the handoff + client for them to consume.

**Checkpoint:** `atlas-m11-operational-readiness-checkpoint` (this branch). All prior recovery tags preserved; nothing pushed; production deployment deferred (needs authorization).
