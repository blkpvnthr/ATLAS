# ATLAS — Consolidated M8.1 + M9 Implementation Report

**Branch:** `m9-science` → checkpoints `atlas-m8.1-checkpoint`, `atlas-m9-checkpoint`.
**Date:** 2026-12-07 · Host: aarch64-apple-darwin (Apple M5 Max, 18 cores, 48 GiB), Rust 1.100.1, Python 3.11.8.
Simulation / recommendation / controlled-experiment only. **External budget $0.00.** Nothing pushed; all prior branches/tags preserved.

## 1. Independent M8 reconciliation (#1)
`c647c9d` = `atlas-m8-checkpoint`, clean; **explicit exit statuses** fmt=0, clippy=0, test=0 (183 pass); concurrent worker + 6.38× parallel speedup reproduced; no billable deps. Honest gaps (representation dispatch not yet wired; MPS/Metal unimplemented) carried into M8.1. See `docs/M8_RECONCILIATION.md`.

## 2. M8.1 engineering convergence (`atlas-m8.1-checkpoint`, 193 tests)
- **Metal / Complex32 precision (M8.1.1, #2):** `atlas-sim::precision` — an f32 statevector + a **Complex32 precision contract** validated against the Complex64 reference (fidelity/prob/amp error, norm drift), with accuracy-gated admission and **explicit f64 fallback** (never silent). Apple Metal device discovered (`Apple M5 Max`) and the `metal` crate (0.33) is available; the **GPU compute kernels are classified SCAFFOLDED** (unfinished engineering: MSL shaders + reviewed FFI) — not claimed, not fabricated.
- **MPS (M8.1.2, #3):** SCAFFOLDED — requires a validated complex SVD (nalgebra/faer evaluated); the representation + memory model exist, operational evolution does not. Not claimed complete.
- **Representation dispatch (M8.1.3, #4):** `atlas-sim::dispatch` — the **selected representation now determines the execution path** (statevector f64 / Complex32 / density matrix), recording requested/selected/actual + precision + fallback. Verified: density-matrix request runs density matrix; over-budget exact without fallback is rejected (accuracy not reduced); Complex32 admits or falls back; MPS honest-errors or falls back with a recorded reason.
- **Resource QUBO closure (M8.1.4, #5):** scheduling QUBO→QAOA recovers the exhaustive-optimal makespan; allocation + placement + scheduling all verified vs classical optima.
- **Portability (M8.1.5, #6):** honest — Linux ARM64 is platform-neutral by construction but **execution-unverified** (no authorized Linux host); Lightning Kokkos/Tensor unavailable (uninstalled), not CUDA-gated.

## 3. M9 independent scientific verification (`atlas-m9-checkpoint`, 204 tests) — crate `atlas-verify`
- **Scientific claims registry (M9.1, #8):** 15 machine-readable claims, each with statement, assumptions, context, **independent reference method**, acceptance criteria, limitations, uncertainty, reproduction command, version, and maturity. 13 InternallyVerified, 2 SCAFFOLDED (metal-gpu, mps-sim). Unit-test passing is explicitly *not* treated as sufficient evidence by itself.
- **Evidence packaging (M9.2, #9):** content-addressed (SHA-256) **immutable** evidence packages; order-independent content hash; integrity verification; **superseding preserves history** (never rewrites).
- **Verification interface (M9.3, #10) + STRIX (M9.4, #11, #12):** 7 verdicts (VERIFIED … NOT_APPLICABLE); a traceable `VerificationVerdict` anchored to the evidence content hash; an **ATLAS local contract harness** (clearly labeled *not* independent STRIX). **STRIX status = PENDING** (no repository/endpoint present); the ATLAS-side contract is implemented and locally contract-tested, and `submit_to_strix` **fails closed — never fabricates a verdict**.
- **Independent mathematical verification (M9.5, #13):** the foundational claims each use a reference *distinct from the implementation under test* (QFT vs explicit DFT matrix; VQE vs dense diagonalization; parameter-shift vs finite-difference + analytic + PennyLane adjoint; cross-framework vs external simulators; parallel vs scalar; QAOA vs exact DP/exhaustive). Recorded in the registry.
- **Statistical / resource qualification (M9.6, M9.7, #14, #15):** the adaptive-selection regret/calibration experiment and the resource-optimization (allocation/placement/scheduling/compression) verifications are recorded as claims with their reference methods and honest limitations (native backends latency-indistinguishable → regret at noise floor).
- **Bronze/Silver/Gold convergence (M9.8, #16):** the registry + verdicts make explicit the distinction between **internal ATLAS qualification** (local harness) and **independent (STRIX/GLACIAL) qualification** (pending). Internal verification does not auto-promote to independently-verified Gold.
- **Reproducibility / audit / Observatory (M9.9, M9.10, M9.11, #17–#19):** reproduction commands are embedded per claim; the `atlas verify` demonstration persists `claims_registry.json` + `verification_report.json` with per-claim verdicts + evidence hashes; the zero-cost audit (policy gate, no bypass path) is covered by the `zero-cost-policy` claim and provider/meta tests.

**Demonstration (#20):** `atlas verify` prints the 15-claim verdict table (13 VERIFIED, 2 INSUFFICIENT_EVIDENCE for scaffolded claims), STRIX PENDING, and the internal-vs-independent note; persists the registry + report.

## 4. Maturity & acceptance ledger (#22)
VERIFIED: Complex32 precision contract + fallback; representation dispatch; scheduling QUBO = optimum; claims registry; content-addressed evidence + integrity + superseding; local verification harness + verdicts; STRIX contract (local-tested). SCAFFOLDED/BLOCKED: Metal GPU compute (device discovered, f32 contract ready), MPS evolution (needs complex SVD), independent STRIX verification (no endpoint). DEFERRED: physical execution; M10 GLACIAL frontend.

**Acceptance (#19, explicit exit statuses):** `cargo fmt --all --check` → 0 · `cargo clippy --workspace --all-targets -D warnings` → 0 · `cargo test --workspace` → 0 (**204 passed, 0 failed**) · live multi-framework + concurrent workers ✓ · scalar Complex64 used as numerical reference ✓ · no M0–M8 regressions.

## 5. Remaining research & implementation (#24)
- **Metal GPU kernels**: MSL compute shaders + reviewed FFI behind the Complex32 contract, with f64-CPU parity measurement — the single biggest remaining engineering item.
- **MPS**: integrate a validated complex SVD (faer/nalgebra) for truncating MPS evolution with discarded-weight tracking.
- **Independent STRIX verification**: requires a STRIX endpoint/repository — pending availability + authorization; the ATLAS-side contract is ready.
- **Linux ARM64** execution validation on an authorized host; Lightning Kokkos CPU build.
- **M10**: GLACIAL Quantum Observatory integration (production frontend — out of scope until M10).
