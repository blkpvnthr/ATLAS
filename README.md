# ATLAS

**A**utonomous **T**oolkit for **L**earning **A**lgorithmic **S**olutions — a Rust-native, quantum-first scientific computing engine for mathematical problem formulation, quantum algorithm selection, native quantum simulation, differentiable quantum optimization, and scientifically reproducible execution across multiple quantum frameworks.

> Status: **M0–M9 complete.** Foundation + differentiable multi-framework execution (M0–M3), seven algorithm families + registry (M4), cross-framework convergence + adjoint differentiation (M4.1), autonomous meta-optimization (M5), persistent workers + real backend execution + stats + quantum kernel (M5.1), and autonomous resource optimization — observatory, dataset characterization, real-codec compression, allocation/placement/scheduling/cache (M6), and a zero-cost provider policy + hardware readiness (M7), and hardware acceleration — CPU parallelism, density-matrix representation, hardware/representation selection (M8). Simulation / recommendation / controlled-experiment mode only; **external execution budget $0.00** (billable providers disabled). See `docs/MILESTONE_LEDGER.md`.

## What works (verified)

- **Rust-native core** — unified optimization contract, QUBO/Ising with an exact energy-preserving transform, constraint encoding (penalty + binary slack), independent classical reference solvers.
- **Exact quantum simulation** — f64 statevector with in-place gate kernels, probabilities, relative phases, reduced density matrices, von Neumann entanglement entropy, diagonal Hamiltonians.
- **Differentiable QC** — exact parameter-shift gradients, verified against finite differences, analytic derivatives, and PennyLane (agreement ≈2.5e-11).
- **Operational multi-framework execution** — one canonical circuit runs on `rust.statevector`, `qiskit.aer`, `cirq.simulator`, `cirq.qsim`, `pennylane.default_qubit`, `pennylane.lightning_qubit`; exact backends agree to 6.5e-13.
- **Resource-aware digital twin**, **bounded async telemetry** (backpressure + cancellation), **experiment persistence + deterministic replay**.
- **End-to-end workload** — constrained computational memory allocation, QAOA-optimized, cross-framework verified, compared to a classical optimum, with full provenance and a 3-D Q-sphere validation harness.

## Workspace

| Crate | Role |
|-------|------|
| `atlas-core` | optimization contract, numeric types, errors |
| `atlas-opt` | QUBO/Ising, transforms, encoding, classical solvers |
| `atlas-quantum` | circuit IR, statevector sim, state extraction, Hamiltonians |
| `atlas-algorithms` | backend contract, QAOA, parameter-shift gradients, optimizers |
| `atlas-interop` | canonical multi-framework execution interface + selection |
| `atlas-twin` | resource-aware quantum digital twin |
| `atlas-observatory` | versioned event contracts + async telemetry bus |
| `atlas-experiment` | provenance persistence + deterministic replay |
| `atlas-workload` | end-to-end memory-allocation workload |
| `atlas-meta` | autonomous meta-optimization: characterization, capability/resource, stochastic inference + stats, strategy optimization, evidence tiers, feedback loop |
| `atlas-resource` | resource optimization: system observatory, dataset characterization, real-codec compression, allocation, placement, scheduling, cache, unified cycle, QAOA convergence |
| `atlas-provider` | zero-cost fail-closed cost policy, provider classification, hardware-readiness contracts |
| `atlas-sim` | hardware registry, Complex32 precision contract, density-matrix representation, representation selection/dispatch |
| `atlas-verify` | scientific claims registry, content-addressed evidence packages, verification interface (STRIX-ready) |
| `atlas-cli` | runner + telemetry + Q-sphere + multi-algorithm + autonomous-execution + resource harnesses |
| `python/atlas_bridge` | Qiskit/Cirq/PennyLane operational adapters |

## Quick start

```bash
# Hermetic Rust acceptance (no Python required):
cargo test --workspace

# Full multi-framework run (set up the venv first — see docs/REPRODUCIBILITY.md):
cargo run -p atlas-cli --release -- --depth 2
#   → artifacts/{events.jsonl, experiment.json, report.json, qsphere.html}
#   --native-only runs without any framework.
```

See `docs/` for the assessment, canonical architecture, milestone ledger, verification and benchmark reports, the Observatory event spec, and the reproducibility package.

## Scientific integrity

Every emitted quantum state is computed from an actual simulation; framework results are labeled with their own provenance and never substituted by native states. All negative/limited results are retained. Framework agreement is numerical cross-validation, **not** a claim of physical quantum advantage. No paid or physical quantum execution is performed.
