# ATLAS — Consolidated M7.1 + M8 Implementation Report

**Branch:** `m8-hardware` → checkpoints `atlas-m7.1-checkpoint`, `atlas-m8-checkpoint`.
**Date:** 2026-12-07 · Host: aarch64-apple-darwin (Apple M5 Max, 18 cores, 48 GiB), Rust 1.100.1, Python 3.11.8.
Simulation / recommendation / controlled-experiment only. **External budget $0.00.** Nothing pushed; all prior branches and tags preserved.

## 1. Independent M7 reconciliation (#1)
`9fd4976` = `atlas-m7-checkpoint`, clean, **165 tests + 7 live tests** pass; QAOA=DP, noise, and 14 CostPolicy tests reproduced; **no billable (D-Wave/Braket) dependency**. Honest gaps carried into M7.1: the CostPolicy gate lived at the provider/CLI layer (not yet in the meta-engine), and the worker pool was mock-tested only. See `docs/M7_RECONCILIATION.md`.

## 2. M7.1 convergence (checkpoint `atlas-m7.1-checkpoint`, 168 tests)
- **M7.1.1 canonical zero-cost enforcement (#2):** `CostPolicy` integrated into the meta-engine's candidate admission (`atlas-meta` → `atlas-provider`). Fail-closed: billable, physical, cloud, unknown-cost, **and unregistered** backends are never admitted — verified even when such a backend is listed "available".
- **M7.1.2 quantum resource convergence (#3):** storage-placement QUBO→QAOA (one-hot + capacity) recovers the **exhaustive optimum** (native, $0); allocation already verified. Scheduling QUBO uses the same construction — PARTIAL.
- **M7.1.3 concurrent real workers (#4):** 12 concurrent jobs across Qiskit/Cirq/PennyLane via **3 real persistent workers** through the bounded `WorkerPool`.

## 3. M8 hardware acceleration (checkpoint `atlas-m8-checkpoint`, 183 tests)

### Hardware capability registry (M8.1, #6) — `atlas-sim::hw`
Detects arch, cores, NEON (baseline on aarch64), AVX2, memory, and **probes Metal via `system_profiler`** (not inferred from OS). On this host: Metal = `Apple M5 Max`, unified memory detected, 18 cores, 48 GiB. Capabilities labeled Detected / Unavailable / Unverified.

### Optimized Rust CPU (M8.2, #7) — `atlas-quantum::accel`
Rayon data-parallel statevector kernel; scalar reference preserved. **Exact numerical parity** vs scalar for n=1–8; measured **6.24× speedup at 18 qubits** (1330 ms → 213 ms), fidelity 1.0. Explicit NEON/SIMD intrinsics: evaluated, not hand-written (unsafe + marginal over the autovectorized Rayon path) → classified future.

### Apple Metal (M8.3, #8) — **documented blocker**
Metal device is **discovered** (`Apple M5 Max`). A *verified double-precision* Metal compute backend is **not implemented**: Metal is single-precision (f32) first-class; a correct backend needs a distinct f32 precision contract + error bounds + unsafe Rust↔Metal FFI + shaders. Per §8 ("implementation or documented blockers") this is classified **SCAFFOLDED/BLOCKED** (discovery done; compute backend pending). No lower precision is silently substituted for required f64.

### Framework acceleration (M8.4, #9)
The six local framework backends and their warm/cold latencies are benchmarked (M5.1 persistent-worker data: qiskit.aer ~28 ms, cirq ~1 ms, lightning ~0.9 ms on QFT5). Lightning Kokkos/Tensor: unavailable (uninstalled; CPU Kokkos buildable in principle) — not NVIDIA/CUDA-gated. No cloud GPU.

### Simulation representations (M8.5, #10, #11) — `atlas-sim`
- **Exact statevector** — the preserved f64 reference.
- **Density matrix** (`density_matrix`): full `4^n` ρ, unitary `UρU†`, single-qubit Kraus channels (depolarizing, amplitude/phase damping, bit-flip). Verified vs statevector (pure states), trace/purity invariants, and analytic channel actions (depolarizing→purity 0.5; amplitude-damping→decay).
- **MPS / tensor networks** — SCAFFOLDED: requires a complex SVD (and eigenvectors) not yet implemented; the registry models bond dimension + memory but no operational MPS evolution is claimed.
- **Sampled/reduced** — modeled in the registry with explicit "partial information" labeling.

### Autonomous representation selection + admission (M8.6, M8.7, #12, #13) — `atlas-sim::representation`
Per-representation memory estimation (`2^n`, `4^n`, MPS `~n·χ²`); hard-constraint admission. Selection honors noise/full-state/memory constraints and **never silently reduces accuracy** — an infeasible exact or noisy request is rejected (verified: 30q exact over budget → None; 20q noisy over budget, no-degradation → None).

### Noise-aware convergence (M8.8, #14)
Density-matrix channels (above) + the trajectory simulator cross-validated: MC trajectory depolarizing `⟨Z⟩` matches the exact density-matrix result within reported Monte-Carlo standard error; analytic `⟨Z⟩ = p−1` confirmed. Simulated noise parameters are explicitly distinguished from (absent) physical calibration.

### Observatory + demonstration (M8.9, M8.10, #19, #20)
`atlas hardware` emits the hardware profile, representation selections, and the scalar-vs-parallel timing/parity; `hardware_profile.json` persisted. Density-matrix/sampled representations are labeled distinctly (no fabricated full Q-sphere when only partial info exists). The signature Q-sphere (M4) is preserved for exact pure states.

### Comparative performance (M8.10, #15, #16)
Scalar vs parallel: 6.24× at 18q, exact parity. Framework warm/cold latencies recorded (M5.1). Numerical parity: parallel == scalar to 1e-12; density matrix == statevector for pure states; MC noise within SE of density matrix.

## 4. Platform portability (#17)
macOS ARM64: fully tested. Linux ARM64: CPU paths are platform-neutral (memory via `/proc/meminfo`, no Apple libs); **not executed here** → classified "compiles/portable-by-construction, execution-unverified" (not claimed verified). Metal is macOS-gated; CUDA absent and disabled.

## 5. Evidence architecture (#22)
Bronze/Silver/Gold (`atlas-meta::memory`) accommodates hardware profiles, performance measurements, precision/representation metadata, and authorization decisions as record payloads. Gold remains criteria-gated; STRIX-verification interface prepared. Internal qualification ≠ independent STRIX verification.

## 6. Maturity ledger (#23)
VERIFIED: cost-policy enforcement, placement QUBO=optimum, concurrent real workers, hardware registry, Rayon CPU acceleration (6.24×, parity), density-matrix representation + channels, representation selection/admission, noise cross-validation. SCAFFOLDED/BLOCKED: Metal compute backend (device discovered), MPS/tensor-network evolution, Lightning Kokkos/Tensor. DEFERRED: physical execution (authorization-gated), M9 STRIX.

**Acceptance (#18):** `cargo fmt --check` ✓ · `cargo clippy --workspace --all-targets -D warnings` ✓ · `cargo test --workspace` **183 passed, 0 failed** ✓ · live incl. concurrent real workers ✓ · scalar used as numerical reference ✓ · no M0–M7 regressions.

## 7. Remaining research & implementation (#25)
- Metal f32 compute backend with a precision contract + f64 CPU verification (blocker: FFI/shaders/precision).
- MPS/tensor networks: implement a complex SVD (+ eigenvectors) to enable truncating MPS evolution.
- Integrate representation selection into the meta-engine's strategy vector (currently a standalone selector).
- Linux ARM64 execution validation; Lightning Kokkos CPU build.
- M9: independent scientific convergence + STRIX verification integration.
