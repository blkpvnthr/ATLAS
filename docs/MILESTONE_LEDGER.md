# ATLAS — Milestone Acceptance Ledger

**Cycle:** M0 → M3 foundational + minimal validated QAOA (M4 demo) + operational multi-framework execution.
**Date:** 2026-12-07
**Host:** aarch64-apple-darwin (macOS ARM64, 18 cores), Rust 1.100.1, Python 3.11.8.

Maturity levels:
- **VERIFIED** — implemented and validated by automated tests/numerical checks retained in-repo.
- **OPERATIONAL** — implemented and demonstrated end-to-end at runtime (integration test or CLI run).
- **SCAFFOLDED** — implemented but not yet validated.
- **DEFERRED** — intentionally out of scope this cycle.
- **BLOCKED** — cannot complete due to a genuine platform/hardware limitation.

## 1. Milestone status

| Milestone | Scope | Status |
|-----------|-------|--------|
| M0 | Cargo workspace, toolchain pin, acceptance harness (fmt/clippy/test/bench), recovery tags | **VERIFIED** |
| M1 | Optimization contract, QUBO/Ising + exact transform, constraint encoding (penalty+slack), classical reference solvers | **VERIFIED** |
| M2 | Circuit IR, exact f64 statevector sim, in-place kernels, state extraction (prob/phase/RDM/entropy), Hamiltonian; **+ parameter-shift differentiation** | **VERIFIED** |
| M3 | Resource-aware digital twin, versioned events, bounded async telemetry (backpressure+cancellation), persistence + deterministic replay; **+ gradient/convergence telemetry** | **VERIFIED** |
| M4 (QAOA only, M3 cycle) | Minimal validated QAOA path (both Nelder–Mead and parameter-shift gradient descent), validated vs exact ground state | **VERIFIED (QAOA only)** |
| **M4 (full)** | Algorithm registry + 7 families: QAOA, Grover, QFT, QPE, Dürr–Høyer, QAE, VQE; deterministic selection; cross-framework QFT/QPE; multi-algorithm Observatory harness. See `docs/M4_REPORT.md`. | **VERIFIED** (87 tests) |
| **M4.1** | General multi-controlled-Z (ancilla v-chain) → cross-framework Grover (n>3); adjoint differentiation == param-shift == native. `docs/M4_1_CONVERGENCE.md`. | **VERIFIED** (92 tests) |
| **M5** | `atlas-meta`: workload characterization, capability/resource model, stochastic performance inference, multi-objective strategy optimization, Bronze/Silver/Gold evidence, adaptive feedback loop, adaptive-vs-fixed experiment. `docs/M5_REPORT.md`. | **VERIFIED** (113 tests) |
| **M5.1** | Persistent multi-framework workers (frameworks import once) + real per-backend execution/latency; statistical convergence (Student-t/quantile/bootstrap/robust); experimental quantum kernel. `docs/M6_REPORT.md §2`. | **VERIFIED** (122 tests) |
| **M6** | `atlas-resource`: read-only system observatory, dataset characterization, real-codec compression optimizer, memory allocation, storage placement, scheduling, cache, unified cycle. `docs/M6_REPORT.md`. | **VERIFIED** (144 tests) |
| **M7** | `atlas-provider` zero-cost fail-closed policy + provider classification (Braket/D-Wave disabled) + hardware-readiness contracts; concurrent worker pool; M6.1 QAOA=DP convergence; noise-aware trajectory sim. `docs/M7_REPORT.md`. Budget $0.00 enforced. | **VERIFIED** (165 tests) |
| **M7.1** | CostPolicy integrated into meta-engine admission (fail-closed, unregistered rejected); storage-placement QUBO=exhaustive optimum; concurrent real-worker qualification (Qiskit/Cirq/PennyLane). `docs/M8_REPORT.md §2`. | **VERIFIED** (168 tests) |
| **M8** | `atlas-sim` hardware registry (Metal probed), Rayon CPU acceleration (6.24×, exact parity), density-matrix representation + Kraus channels, representation selection/admission (accuracy never silently reduced), noise cross-validation. Metal compute + MPS = documented blockers. `docs/M8_REPORT.md`. | **VERIFIED** (183 tests) |
| **M8.1** | Complex32 precision contract + f64 fallback (Metal GPU kernels SCAFFOLDED); representation dispatch (selected determines execution); scheduling QUBO = optimal makespan. `docs/M9_REPORT.md §2`. | **VERIFIED** (193 tests) |
| **M9** | `atlas-verify`: scientific claims registry (15 claims), content-addressed immutable evidence packages (SHA-256), verification interface + verdicts + local harness; STRIX integration PENDING (contract ready, never fabricated). `docs/M9_REPORT.md`. | **VERIFIED** (204 tests) |
| Multi-framework | Operational Qiskit/Cirq/PennyLane backends via interop contract, deterministic selection, cross-framework verification | **OPERATIONAL** |
| Workload | End-to-end constrained memory allocation across all backends | **OPERATIONAL** |
| Observatory | Backend event contracts + isolated Q-sphere validation harness | **VERIFIED (backend) / SCAFFOLDED (harness)** |
| M5–M8 | — | **DEFERRED** |

## 2. Mandated per-integration maturity classification (amendment §10)

| Capability | Maturity | Evidence |
|------------|----------|----------|
| Native Rust quantum simulation | **VERIFIED** | `atlas-quantum` 13 unit + 3 property tests; analytic circuits, normalization, Bell entanglement, RZZ decomposition |
| Qiskit operational execution | **OPERATIONAL** | `bridge_live::qiskit_cirq_pennylane_match_native_statevector`; CLI run: `qiskit.aer` ⟨H⟩ matches native to 6.5e-13, fidelity 1.0 |
| Cirq operational execution | **OPERATIONAL** | Same live test; `cirq.simulator` exact (fidelity 1.0), `cirq.qsim` single-precision (fidelity 1.0000000527, ⟨H⟩ dev 3.2e-5 — recorded, not hidden) |
| PennyLane operational execution | **OPERATIONAL** | Same live test; `default_qubit` & `lightning_qubit` fidelity 1.0 |
| Native Rust differentiation | **VERIFIED** | `gradient::parameter_shift_matches_finite_difference`, `single_rx_gradient_matches_analytic`, `qaoa_parameter_gradient_matches_finite_difference` |
| PennyLane differentiation | **OPERATIONAL + VERIFIED vs native** | `bridge_live::pennylane_gradient_matches_native_rust_gradient`: PennyLane parameter-shift vs Rust parameter-shift max|Δ| = 2.5e-11 |
| Cross-framework numerical verification | **OPERATIONAL** | Orchestrator computes per-backend fidelity/expectation/gradient deviations; exact backends agree to 6.5e-13 |
| Physical quantum execution | **DEFERRED** (by directive — simulation/recommendation mode only) | No paid/physical execution attempted |
| GPU acceleration | **BLOCKED** | `lightning.gpu/kokkos/tensor` plugins unavailable; GPU variants need CUDA absent on this ARM Mac (probed and recorded) |
| Quantum digital twin integration | **VERIFIED (resource model) / OPERATIONAL (telemetry)** | `atlas-twin` 4 tests; twin admission in workload; telemetry adapts to algorithm/backend/params via events |

## 3. Adapter capability matrix (amendment §3)

| Capability | rust.statevector | qiskit.aer | cirq.simulator | cirq.qsim | pennylane.default_qubit | pennylane.lightning_qubit |
|-----------|:---:|:---:|:---:|:---:|:---:|:---:|
| Framework identification | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Capability discovery | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Circuit construction | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Parameter binding | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Circuit execution | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Statevector extraction | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Measurement sampling | ✅(derived) | ✅ | ○ | ○ | ○ | ○ |
| Observable / Hamiltonian expectation | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Intermediate-state extraction | ✅ | ○ | ○ | ○ | ○ | ○ |
| Execution cancellation | ✅ | ✅(timeout) | ✅(timeout) | ✅(timeout) | ✅(timeout) | ✅(timeout) |
| Resource-limit enforcement | ✅(twin) | ✅(max_qubits) | ✅ | ✅ | ✅ | ✅ |
| Structured error reporting | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Scientific provenance | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Automatic differentiation | ✅(param-shift) | ○ | ○ | ○ | ✅ | ✅ |
| Parameter-shift differentiation | ✅ | — | — | — | ✅ | ✅ |
| Adjoint differentiation | ○ (not impl) | — | — | — | ✅(available) | ✅(available) |

✅ implemented & exercised · ○ not wired this cycle · — not applicable

## 4. End-to-end acceptance (amendment §9) — demonstrated in one CLI run

| # | Step | Result |
|---|------|--------|
| 1 | Workload enters Rust runtime | ✅ `MemoryAllocationWorkload::demo()` |
| 2 | Mathematical formulation | ✅ maximize utility s.t. memory budget |
| 3 | Canonical parameterized circuit | ✅ QAOA ansatz (7 qubits: 4 items + 3 slack) |
| 4 | Execute through Qiskit | ✅ `qiskit.aer` |
| 5 | Execute through Cirq | ✅ `cirq.simulator` + `cirq.qsim` |
| 6 | Execute through PennyLane | ✅ `default_qubit` + `lightning_qubit` |
| 7 | Execute through native Rust | ✅ `rust.statevector` |
| 8 | PennyLane computes gradients | ✅ parameter-shift via `lightning.qubit` |
| 9 | Native Rust computes gradients | ✅ parameter-shift |
| 10 | Iterative variational optimization | ✅ QAOA depth-2 (527 evals) |
| 11 | Cross-framework comparison | ✅ exact backends agree 6.5e-13; grad 2.5e-11 |
| 12 | Genuine quantum-state telemetry | ✅ per-layer amplitudes/probs/entropy/⟨H⟩ events |
| 13 | Solution reconstruction + verification | ✅ feasible recommendation, matches classical utility 8.0 |
| 14 | Complete scientific provenance | ✅ `events.jsonl`, `experiment.json`, deterministic replay verified |

## 5. Known gaps / remaining work

- QAOA at low depth is heuristic; the demo recommendation matches the classical **optimal utility** but QAOA global optimality is not guaranteed (noted in the run's honesty log).
- Adjoint differentiation: PennyLane exposes it (selectable via `diff_method`), but no in-repo validation test yet → treat as SCAFFOLDED.
- Sampling/measurement wired for qiskit only; other backends derive probabilities from the statevector.
- GPU Lightning devices BLOCKED pending CUDA hardware + compatible builds.
- Physical quantum execution intentionally not attempted (authorization/operational restriction).
