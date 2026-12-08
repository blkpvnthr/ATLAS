# ATLAS ↔ C-Engine ↔ GLACIAL ↔ STRIX — Corrected Cross-Branch Reconciliation

**Scope:** corrects the earlier *main-only* C-Engine assessment with a cross-branch/worktree reconciliation, and maps GLACIAL across branches. Read-only discovery (no repo but ATLAS was modified). External budget **$0.00**.

## 1. Engine responsibilities (preserved)
- **ATLAS** (`/Users/blkpvnthr/Desktop/ATLAS`, Rust): general-purpose mathematical optimization, computational experimentation, adaptive algorithm selection, quantum simulation, resource allocation. **Independently runnable — no mandatory dependency on C-Engine/STRIX/GLACIAL in its computational core.**
- **C-Engine** (`/Users/blkpvnthr/C-engine`, Python+native): financial temporal pattern discovery, predictive inference, empirical validation, portfolio intelligence, independently risk-gated execution.
- **STRIX** (`/Users/blkpvnthr/STRIX`): independent scientific evidence verification (closed-loop; no inbound external-verify endpoint).
- **GLACIAL** (`/Users/blkpvnthr/BLKPVNTHR-OS`, Vite/React): research orchestration, knowledge aggregation, scientific lifecycle governance, validated-method retention, and the ATLAS Quantum Observatory UI.

## 2. ATLAS state
- Branch `m9.1-convergence` @ `5eb1492` (this reconciliation + M9.1 engineering). Tag `atlas-m9.1-checkpoint`. All 12 prior checkpoints preserved (`atlas-m0-baseline` … `atlas-m9-checkpoint`), plus `m10-integration` branch.
- **Uncommitted Cargo.lock investigation (resolved):** the modification was entirely ATLAS-internal — the `metal` GPU dependency tree (from `d3fcaf5`) plus the parked `atlas-service` axum deps. No third-party/user change existed. Committed with M9.1.
- M9.1 engineering: **Metal GPU backend operational** (`atlas-sim::metal_backend`, MSL shaders validated vs f64 CPU to f32 tolerance), **MPS operational** (`atlas-sim::mps`, self-contained complex SVD, validated vs exact statevector <1e-9), STRIX stays fail-closed PENDING.

## 3. C-Engine — CORRECTED cross-branch matrix
**The prior assessment read only `main`, where PMTDE does not exist at all.** PMTDE lives on `integration/pmtde-*` branches.
- **Most complete:** `integration/pmtde-v3-m8-continuation @ 7046ad7` (== tag `pmtde-v3-m8-local`), checked out in worktree `/Users/blkpvnthr/C-engine/.claude/worktrees/pmtde-v2-m1` (clean). "M8 continuation" has no commits beyond M8 yet (continuation == m8 == `7046ad7`).
- **Checkpoints verified (hash-exact):** `pmtde-v2-m3-local@0ef6dc6`, `-m4-local@8234724`, `-m5-local@0d86939`, `pmtde-v3-m7-local@73a46f6`, `pmtde-v3-m8-local@7046ad7`. ✅ all resolve; short hashes match.
- **The six named M8 files all exist & are real** under `cengine/pmtde/m8/`: `candles.py` (E41 candle geometry + validity masks), `patterns.py` (E42 versioned deterministic classifiers), `temporal_tensor.py` (causal 8-domain windows, fit-on-train norm), `representation.py` (PCA/KMeans baselines, model-independent encoder), `pattern_registry.py` (version-aware, recognition/prediction/economic separated), `forecasting_baseline.py` (causal conditional forward-return distribution, net-of-cost). Also `robust_inference.py`, `temporal_encoder.py`.
- **Honest status:** deterministic foundation VERIFIED; **predictive & economic significance REJECTED** (E43/E44 mean net ≈ −0.04%; significance is a large-n artifact); deep encoders/MoE/offline-RL/MLX PARTIAL or deferred; STRIX BLOCKED; **Gold eligibility BLOCKED** (no uncontaminated eval; no execution path reached; Accounts 01/02 + production champion untouched).
- **Experiment registry:** no single master file — ids are keys across per-milestone JSON under `reports/pmtde/<milestone>/`. Union used ≈ E01–E11, E41–E54. **Highest = E54; E55–E70 free.** New ids ⇒ add per-milestone ledger/experiment JSON + a `scripts/` driver, matching existing schemas.
- **Integration seam (no brokerage/credential contact):** `cengine/event_bus.py` `MarketEventBus` (asyncio, bounded per-subscriber queues, drop-oldest backpressure, spare subscriber channels per `INTEGRATION.md`). Order path `OrderManager → native RiskEngine → AlpacaExecutionVenue` is **not** reachable by an external optimizer. `atlas-credentials.env` exists (not read). Python **3.11.8** (pyenv); native `_cengine_native` + `cengine.metallib` built; **all PMTDE code is pure numpy/sklearn CPU — OCI-ARM64-portable, no mandatory MLX/torch.**

## 4. GLACIAL — cross-branch map
- **No ATLAS Quantum Observatory exists on ANY branch** (zero hits for atlas/observatory/q-sphere/qsphere/bloch under `src/`). **Net-new build — no scaffold to collide with.**
- **No 3D/WebGL lib on ANY branch** (no three/@react-three/*/babylon). Add three.js + R3F from scratch.
- **Shell/auth/router/nav canonical branch:** `STRIX` (React 19.2.7, Vite 8.1.1, TS ~6.0.2, npm, Supabase guest-first auth). **Standalone-engine template:** `feature/cengine-trading-dashboard` (worktree `/Users/blkpvnthr/blkos-trading-dash`) — `src/features/trading/` + `/engines/trading`. Mirror it for ATLAS.
- **Integration convention:** `src/features/<svc>/api/client.ts` reading `VITE_<SVC>_API_BASE`, attaching the Supabase bearer token, typed `<Svc>ApiError`, ok/stale/unavailable envelope, never fabricating data. Best template: `src/features/trading/api/client.ts`. Router `src/app/router.tsx` (static `/engines/atlas` before `/engines/:key`), nav `src/app/nav.ts`, registry `src/data/seed/engines.ts`.
- Existing surfaces built: Strategy Lab (`/strategy-lab`), Knowledge Base (`/knowledge-base`), Memory (`/memory`, `/project-memory`), research orchestration (`/research-division` via `strix-research` edge function). "Gold Memory" not yet a concrete surface.

## 5. STRIX — verification boundary
STRIX is a closed-loop evidence-grounded verifier. **No inbound contract** for an external engine to submit evidence and receive a verdict (verifiers need STRIX's own lineage objects; `submit_claim` is an in-process model tool). ATLAS↔STRIX direct verification is architecturally prohibited; ATLAS emits **generic content-addressed evidence** and keeps `submit_to_strix` **fail-closed PENDING** (no fabricated verdict). ATLAS's SHA-256 hex evidence hash already matches STRIX's `AgentEvidence.content_hash` contract.

## 6. Corrected integration-gap matrix (ATLAS-side, locally actionable)
| Capability | ATLAS foundation (reuse) | Gap to build |
|---|---|---|
| Generalized optimization workload contract | `atlas-workload`, `atlas-opt`, `atlas-meta`, `atlas-resource`, `atlas-verify` | Domain-independent `OptimizationRequest/Result` (12 kinds), declarative objectives + registered handlers (no RCE) |
| Feature selection (§7) | `atlas-opt` QUBO/Ising + BruteForce/SimulatedAnnealing | Relevance/redundancy/cost/cardinality/group model → QUBO; exact/greedy/annealing/QAOA baselines; objective-equivalence tests |
| Temporal-window / hyperparameter (§8) | — | Generic discrete/continuous/conditional search + random-search/classical baselines |
| Adaptive algorithm selection (§10) | `atlas-meta` characterize/strategy | Characterize optimization workloads; recorded solver-selection rationale |
| QUBO + quantum-kernel experiments (§11–12) | `atlas-opt`, QAOA, `atlas-algorithms::qkernel`, statevector | Feature-selection QUBO vs exact/SA/QAOA; kernels vs linear/poly/RBF on identical partitions |
| Variational predictive (§13) | `vqe`, `gradient` (param-shift) | Supervised variational objectives + observables/loss; classical comparison |
| Expert-weight / multi-objective (§14–15) | `atlas-opt`, `atlas-meta` Pareto | Simplex-constrained weighting; multi-objective with hard/soft split |
| Resource optimization (§16) | `atlas-resource` (alloc/place/schedule/cache/compress) | Research-job scheduling + isolation; reuse as-is |
| External service layer (§ clarification) | `atlas-interop` persistent workers | `atlas-service` HTTP/WS wrapping the runtime (in progress) |
| C-Engine connector (§17) | `atlas-interop` protocol/pool | Transport-independent optimization contract over event-bus/local IPC + authenticated HTTP; process isolation |
| GLACIAL Observatory (§22) | `atlas-observatory` Amplitudes/Q-sphere events | `src/features/atlas/` + 3D Q-sphere fed by real artifacts |
| Evidence export / STRIX (§20) | `atlas-verify` SHA-256 evidence, 7-variant Verdict | Keep fail-closed; generic export consumed by C-Engine/GLACIAL lifecycle |

## 7. Blockers / owner decisions
1. **C-Engine predictive edge is REJECTED/inconclusive** at M8 — ATLAS optimization proceeds on the general/classical side; final predictive qualification is BLOCKED on uncontaminated eval data (C-Engine's responsibility).
2. **No STRIX inbound contract** — independent verification stays PENDING; not an ATLAS defect.
3. **C-Engine connector requires an authorized C-Engine integration branch/worktree** (Python 3.11.8, native build) — ATLAS must stay out of C-Engine's address space and brokerage path.
4. **Gold admission is blocked** — ATLAS success alone is not Silver/Gold eligible; GLACIAL lifecycle + STRIX govern promotion.
