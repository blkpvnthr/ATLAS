# ATLAS ↔ C-Engine — M8.1 Interoperability Report

**ATLAS** `m9.1-convergence @ c774e18` (clean). Simulation/recommendation only; **external budget $0.00; nothing pushed.** Engine responsibilities preserved: ATLAS = generic optimization/experimentation/quantum-sim/resource; C-Engine owns pattern discovery, prediction, evaluation, risk, execution; STRIX independent, invoked only through C-Engine (no direct ATLAS→STRIX).

## 1. Cross-repository baseline reconciliation (#1) — with a CRITICAL concurrency finding
The directive's stated C-Engine baseline (`integration/pmtde-v3-m8-continuation @ 7046ad7`, tag `pmtde-v3-m8-local`, worktree `pmtde-v2-m1`) is **stale**: independent verification found the C-Engine repo **under active concurrent modification by other sessions**, with refs moving/deleting within seconds:
- `pmtde-v3-m8-local` has moved `7046ad7 → e5c6621`.
- `integration/pmtde-v3-m8-continuation` advanced `7046ad7 → a86fbca → e76e454 → 1476dd3 → 74cad23` (reflog) and at times its ref did not resolve.
- `pmtde-v3-m9-atlas-integration-local` moved `74cad23 → ec8b75f → (deleted)`.
- The `pmtde-v2-m1` worktree is now **locked on `integration/pmtde-v3-m10-parallel`** (the parallel effort has reached M10/M11); many worktrees exist (account2, M10, m10-canonical, m11, …).
- **My own** C-Engine checkpoint tag `pmtde-v3-m9-atlas-connector-local` was **deleted** by the concurrent process; my commit `0f76476` survives as the `integration/atlas-optimization` worktree HEAD.

**Immutable anchors** (commits, not refs): `7046ad7` (M8), `74cad23` (M8C/M9, contains contract B), `0f76476` (my connector A). These are stable to read. **Production `main` and Accounts 01/02 untouched by me.**

**Consequence:** C-Engine **write** operations (branch creation, commits, tags, worktrees) are **UNSAFE right now** — they would race the concurrent implementer and be clobbered. See §8 blocker.

## 2. ATLAS capability assessment (#2) — 6-level classification
| Capability | Class | Evidence |
|---|---|---|
| Classical combinatorial / QUBO / Ising | **OPERATIONAL** | `atlas-opt` (exact transform, property tests) + `atlas-optimize` exact/greedy/SA |
| QUBO feature selection (cardinality/groups/mandatory/excluded) | **VERIFIED** | `atlas-optimize::feature_selection` (exact==optimum, constraints verified) |
| Constrained optimization | **OPERATIONAL** | penalty + binary-slack; simplex (expert-weight) |
| Continuous optimization | **PARTIAL** | expert-weight projected-gradient simplex; no general continuous solver |
| QAOA | **OPERATIONAL (sim-only)** | `atlas-optimize` QUBO→Ising→QAOA matches exact; `atlas-algorithms::qaoa` |
| Quantum kernels | **OPERATIONAL (sim-only)** | `atlas-algorithms::qkernel` (fidelity kernel); not yet on the optimize service path |
| Variational optimization | **OPERATIONAL (sim-only)** | VQE + parameter-shift (`atlas-algorithms`) |
| Stochastic inference | **OPERATIONAL** | `atlas-meta::stats` (Welford, Student-t, bootstrap, quantile, MAD) |
| Multi-objective optimization | **PARTIAL / SCAFFOLDED** | `atlas-meta` Pareto; `MultiObjective` kind in contract, solver not yet wired to the service |
| Resource optimization | **OPERATIONAL** | `atlas-resource` alloc/place/schedule/cache/compress (+ QAOA=classical optimum) |
| Adaptive backend/algorithm selection | **OPERATIONAL** | `atlas-meta::engine`; `atlas-optimize::solver` adaptive w/ recorded rationale |
| Numerical precision | **OPERATIONAL** | Complex64 reference + Complex32 contract w/ explicit fallback |
| Simulation representations | **OPERATIONAL** | exact statevector / density matrix / **MPS** (validated <1e-9) / Complex32 / **Metal GPU** |
| Hardware acceleration | **OPERATIONAL (Apple Silicon) / BLOCKED (Linux ARM64 exec-unverified)** | Metal GPU validated vs f64; Rayon CPU |
| Evidence export | **OPERATIONAL** | `atlas-verify` SHA-256 content-addressed packages; service evidence hashes |
| Computational service interface | **OPERATIONAL** | `atlas-service` HTTP `/api/v1` + WebSocket; 9 tests + live browser E2E |
| Durable job registry (client) | **OPERATIONAL** | `atlas_client.jobs.JobRegistry` (SQLite; idempotent/recovery/fail-closed), live-tested |
| Live C-Engine→ATLAS submission | **OPERATIONAL (service+client ready) / integration commit BLOCKED** | connector + registry verified live; C-Engine-side wire-up blocked on write-exclusivity |

Algorithm demonstrations are **not** treated as evidence of financial predictive validity.

## 3. Contract reconciliation (#3, #6) — A ⊕ B
Two seams exist and are **complementary, not competing**:
- **A — operational transport** (mine, ATLAS repo): `python/atlas_client` connector + `jobs.JobRegistry` over the **live** `atlas-serve`.
- **B — C-Engine job model** (`cengine/pmtde/m9/atlas_contract.py @ 74cad23`): `OptimizationJob`/`OptimizationResult`/`RunState`/`Provenance` + `allow_physical`/`max_budget_usd` invariants. B explicitly records that it returns **BLOCKED** because *"ATLAS's HTTP/WS optimization-job service does not yet functionally exist."*

**That premise is now obsolete** — ATLAS's service exists and is verified. `atlas_client.jobs` was deliberately **aligned to B's model** (same `RunState` lifecycle, same invariants, matching field names). **Canonical reconciliation (to apply on the C-Engine side under write-exclusivity):** B's `AtlasClient.submit()` delegates to `atlas_client.JobRegistry`, flipping B from BLOCKED → OPERATIONAL, with B's `qubo.py` as the local fallback/baseline. No duplication; one seam.

## 4. Operational vertical slice (#8) + durable registry (#7)
- **§8 durable registry — DONE** (`atlas_client.jobs`, committed `28e2a99`): SQLite persistence, idempotent submission + duplicate detection, bounded/terminal states, restart recovery, evidence integrity, fail-closed. Live-verified.
- **§10 vertical slice** — the end-to-end feature-selection slice (real M8 `feature_matrix` → relevance/redundancy → ATLAS selection → forecasting-baseline evaluation) was demonstrated earlier as **E56** (synthetic positive control; recovered the injected predictive features, validation R² 0.986 vs 0.015 baseline, $0.00). Re-landing it on a reconciled C-Engine branch is **BLOCKED** (§8 below).

## 5. Evaluation-data governance (#10, §12)
- ATLAS never accesses raw/evaluation data; the caller supplies **train-only** coefficients + fingerprints (`dataset_fingerprint`, `train_boundary`, content-keyed idempotency). The durable registry records request/result/evidence lineage.
- **Predictive qualification = BLOCKED.** No genuinely untouched evaluation data is available; C-Engine's own M8/M8C ledgers already report predictive & economic significance **REJECTED** (E43/E44, mean net ≈ −0.04%), Gold **REJECTED**, STRIX **BLOCKED**. Synthetic fixtures establish **software correctness only**, never market validity. Chronological train/validation/test partitioning, purging/embargo, point-in-time availability, and multiple-testing control are **C-Engine responsibilities**; ATLAS enforces train/validation-boundary *presence* and refuses to compute without it.

## 6. E56–E70 experiment index (#11, §13)
Prior ids E01–E11, E41–E54 preserved; E55 unused. Canonical index **references** existing per-milestone records (does not replace schemas). M8.1 executes **only** the interoperability + classical feature-selection slice; the rest are registered as planned/ready/blocked, **not** completed:
| Id | Title | M8.1 status |
|----|-------|-------------|
| E56 | Mathematical feature selection | **DONE** (positive control; software-correct) |
| E57 | Classical vs quantum feature selection | READY (QAOA path exists; run under exclusivity) |
| E58 | Temporal observation-window optimization | READY (`atlas-optimize::temporal`) |
| E59 | Quantum-kernel pattern recognition | NEEDS service kernel endpoint (kernel is sim-only in-engine) |
| E60 | Classical vs quantum kernel forecasting | BLOCKED on E59 + eval data |
| E61 | Variational directional forecasting | NEEDS variational-predictive service path |
| E62 | Variational distributional forecasting | NEEDS variational-predictive service path |
| E63 | Latent-representation optimization | READY (search over dims via `temporal`) |
| E64 | Regime-conditioned expert weighting | READY (expert-weight simplex QP) |
| E65 | Multi-objective predictive optimization | PARTIAL (multi-objective solver scaffolded) |
| E66 | Resource-aware model selection | READY (`atlas-resource`) |
| E67 | Integrated ATLAS–TPDE architecture | BLOCKED (C-Engine TPDE + exclusivity) |
| E68 | Classical vs quantum computational efficiency | READY (measure exact/SA/QAOA) |
| E69 | Incremental economic value after costs | BLOCKED (uncontaminated eval data) |
| E70 | Cross-regime predictive stability | BLOCKED (uncontaminated eval data) |
Collision note: another effort already references E56/E57 and E59/E62/E64/E68 as planned — the canonical index must *reference*, not re-allocate, those records.

## 7. Scientific qualification boundaries (§15) + zero-cost (§16)
Software correctness ≠ mathematical correctness ≠ numerical verification ≠ predictive validity ≠ statistical/economic significance ≠ STRIX ≠ Gold ≠ execution authorization. M8.1 establishes software + mathematical + numerical correctness only. **No M8.1 result is Gold-eligible; no ATLAS result can authorize an order** (enforced: `allow_physical=False`, `max_budget_usd=0.0`, local-sim-only authorized backends). External budget **$0.00**; D-Wave/Braket/physical/paid all disabled.

## 8. Acceptance (#15, §17) — explicit exit statuses (ATLAS side)
- `cargo fmt --all --check` = **0**, `cargo clippy --workspace --all-targets -D warnings` = **0**, `cargo test --workspace` = **0** (19 crates).
- `atlas-service`: 9 integration tests pass (lifecycle, auth fail-closed, constant-time token, single-use WS ticket, zero-cost reject, feature-selection optimal).
- `atlas_client`: durable registry live test **PASS** (completed/idempotent/recovery/fail-closed); positive-control connector **PASS**.
- Live browser E2E (Observatory) passed with evidence in `docs/evidence/e2e/`.
- **C-Engine pytest (PMTDE m9) + live cross-repo integration + brokerage-isolation tests: NOT RUN** — require C-Engine write/stability (§8 blocker). Optimizer unavailability cannot affect account execution by construction (ATLAS is a separate process; `allow_physical=False`; no brokerage credentials reach ATLAS).

## 9. BLOCKER — C-Engine write-exclusivity required (#18)
The C-Engine repo is being **actively mutated by concurrent sessions** (refs moving/deleting within seconds; my own tag deleted; baseline worktree locked on an M10-parallel branch). Performing the remaining C-Engine-side deliverables — creating `integration/pmtde-v3-m8.1-atlas`, wiring contract B to `atlas_client.JobRegistry`, re-landing the E56 slice, registering the canonical index into `reports/pmtde/atlas/`, tagging `pmtde-v3-m8.1-atlas-local` — would **race that writer and be clobbered**, violating the directive's "preserve recovery tags / verify before modifying" mandates.

**Held pending user confirmation of C-Engine write-exclusivity** (pause other C-Engine sessions, or designate an immutable base SHA to fork from). Everything ATLAS-side (service, durable registry, contract alignment, this report) is complete and verified; the C-Engine wire-up is a small, well-specified change ready to apply the moment the repo is stable.

## 10. Remaining blockers (#18)
1. **C-Engine write-exclusivity** (above) — gates the C-Engine branch, vertical-slice re-land, index registration, and `pmtde-v3-m8.1-atlas-local` checkpoint.
2. **Predictive qualification** — BLOCKED on uncontaminated evaluation data (C-Engine owns; M8 edge REJECTED).
3. **Independent STRIX verification** — PENDING (no inbound contract; via C-Engine only).
4. **Service kernel/variational endpoints** (E59–E62) — need new service paths for quantum-kernel/variational-predictive workloads.
5. **Linux ARM64 execution** — unverified.
