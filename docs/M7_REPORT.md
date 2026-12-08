# ATLAS — M7 Report: Quantum Hardware Readiness & Zero-Cost Provider Integration

**Branch:** `m7-zerocost` → checkpoint `atlas-m7-checkpoint`. **Date:** 2026-12-07.
**Host:** aarch64-apple-darwin, Rust 1.100.1, Python 3.11.8.
**Operating mode:** simulation / recommendation / controlled-experiment only. **External execution budget: $0.00.** Nothing pushed; all prior branches and tags preserved.

Implements the Zero-Cost Quantum Infrastructure Amendment plus M6.1 convergence, concurrent workers, and noise-aware simulation.

## 1. Independent M6 reconciliation
`f0d8a42` = `atlas-m6-checkpoint`, tree clean, 144 tests pass. **Dependency audit:** no D-Wave, Braket, or any billable provider dependency exists anywhere in `crates/`, `python/requirements.txt`, or Cargo manifests (the lone "googleapis-common-protos" entry is a transitive Cirq dependency, not a billable service). ATLAS is already local-only.

## 2. Financial policy — fail-closed (§1, §5)
`atlas_provider::policy` (`CostPolicy`, default): **max budget $0.00; paid, physical, cloud, and auto-billing all disabled; local simulation + local classical enabled.** `authorize(cost)` is fail-closed: `LocalFree` → allowed; `ConfirmedFreeAllocation` simulation at $0 → allowed; **anything billable, physical, cloud, or of unknown/unestablished cost → rejected.** There is no silent fallback to a billable provider. Verified by tests (local allowed; billable/unknown/physical rejected; physical rejected even when "free" unless explicitly opted in *and* $0).

## 3. Provider classification (§2, §3, §4, §6)
`atlas_provider::catalog::standard_catalog()`:

| Provider | Class | Enabled | Note |
|----------|-------|:---:|------|
| rust.statevector, qiskit.aer, cirq.simulator, cirq.qsim, pennylane.default_qubit, pennylane.lightning_qubit | LocalFree | ✓ | local open-source, $0 |
| ibm.hardware | ConfirmedFreeAllocation (physical) | ✗ | only via confirmed free allocation **and** explicit authorization |
| google.hardware | ConfirmedFreeAllocation (physical) | ✗ | only if free research access granted |
| amazon.braket | Billable | ✗ | **DISABLED** (zero-cost policy) |
| dwave.leap | Billable | ✗ | **DISABLED**; D-Wave Ocean may be used locally as optional OSS (not required, not integrated) |

Under the default policy, the **authorized set is exactly the six local simulators** — ATLAS is fully operational with no billable or physical provider. `atlas providers` prints this and persists `providers.json` / `provider_catalog.json`.

**D-Wave removed as a mandatory integration** (it never was one); local simulated annealing (`atlas_opt::SimulatedAnnealing`, explicitly a classical heuristic) is clearly distinguished from physical quantum annealing (none).

## 4. M7 hardware-readiness contracts (§6)
`atlas_provider::contracts`: provider-independent capability discovery, hardware-aware circuit resource estimation (qubits/depth/gate/two-qubit counts), a measurement-based execution request, and the single `authorize_execution` gate (every request passes the policy). `readiness()` reports authorized backends, rejected providers **with accurate reasons** (physical-disabled / cloud-disabled), and `physical_verified: false`. **No physical hardware result is classified verified** — there are none. Validated locally with simulator fixtures. Unavailable hardware does not block any milestone.

## 5. Persistent concurrent workers (§7.3)
`atlas_interop::pool::WorkerPool`: a pool of long-lived workers (each on its own thread owning one persistent process), fed by a **bounded** job queue (backpressure when full), with least-busy dispatch, health detection, and **restart via a factory**. Generic over `PoolWorker` (hermetically tested with a mock: concurrency, restart-on-unhealthy, zero-size rejection) and implemented for the real `PersistentWorker`. Builds on M5.1's persistent worker (frameworks import once).

## 6. M6.1 quantum resource-optimization convergence
`atlas_resource::quantum::allocate_qaoa`: formulates memory allocation as a QUBO → Ising and solves with **QAOA on the native Rust simulator ($0)**, reconstructing the best feasible candidate. Verified to **recover the exact dynamic-programming optimum** on a resource workload. Placement/scheduling are QUBO-expressible by the same construction — classified PARTIAL pending their own encoders.

## 7. Noise-aware simulation
`atlas_quantum::noise::noisy_ising_expectation`: a seeded depolarizing **quantum-trajectory** estimator (random Pauli after each gate with probability `p`, averaged over shots). Verified: `p=0` recovers the exact expectation (Monte Carlo over the clean distribution); heavy noise pulls the expectation toward the uniform mean; deterministic for a fixed seed. Local, $0; honestly not a full density-matrix simulator or physical hardware.

## 8. Maturity & acceptance ledger

| Capability | Maturity |
|-----------|----------|
| Fail-closed cost policy (§5) | VERIFIED |
| Provider classification (§3,§6) | VERIFIED |
| Hardware-readiness contracts (§6) | VERIFIED (local fixtures) |
| Concurrent worker pool (§7.3) | VERIFIED (mock) / OPERATIONAL (real PersistentWorker) |
| M6.1 quantum resource convergence | VERIFIED (QAOA = DP optimum) |
| Noise-aware simulation | VERIFIED (trajectory depolarizing) |
| Placement/scheduling quantum (QUBO) | PARTIAL |
| Physical quantum execution | NOT STARTED / authorization-gated (correctly) |
| Billable providers (Braket, D-Wave Leap) | DISABLED by policy |

**Acceptance (§19 of the prior directive):** `cargo fmt --check` ✓ · `cargo clippy --workspace --all-targets -D warnings` ✓ · `cargo test --workspace` **165 passed, 0 failed** ✓ · live multi-framework (incl. persistent worker) ✓ · no M0–M6 regressions. **No external quantum computing charges incurred** (budget enforced at $0.00; only local simulators used).

## 9. Remaining research & implementation
- QUBO encoders for storage placement & scheduling, solved via QAOA and benchmarked vs the classical baselines.
- Integrate the `CostPolicy` gate directly into the meta-engine's backend selection (currently enforced at the provider/CLI layer; all engine backends are already local/$0).
- Confirmed-free-allocation onboarding for IBM/Google hardware (contracts ready; execution remains disabled and authorization-gated).
- Density-matrix noise model as an alternative to trajectories; richer hardware capability fixtures.
- Physical hardware integration only upon explicit authorization **and** a confirmed free allocation.
