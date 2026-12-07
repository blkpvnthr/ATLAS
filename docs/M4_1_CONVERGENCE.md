# ATLAS — M4.1 Interoperability & Differentiation Convergence Report

**Branch:** `m4-algorithms` → checkpoint `atlas-m4.1-checkpoint`. **Date:** 2026-12-07.

Closes the two outstanding M4 tracks with independent validation.

## 1. General multi-controlled gate interoperability

- Added `atlas_algorithms::mcx`: a general **multi-controlled-Z** via an
  **ancilla-assisted v-chain** (Toffoli AND-chain → `CZ` → uncompute), using only
  `H`/`T`/`Phase`/`CX`/`CZ`. `mcz_ancillas(m) = m-2`.
- Validated: MCZ flips the phase of `|1…1⟩` and **restores all ancillas to `|0⟩`**
  for m=1..5; identity off the all-ones state.
- Grover extended to any `n` via `grover_circuit_general` (search register +
  ancillas). Search-qubit marginal matches the native reference for n=4, n=5.

### Cross-framework result (live)

Grover **n=4** (6 qubits incl. ancillas) executed on Qiskit/Cirq/PennyLane; the
search-qubit marginal matches native:

| Backend | max\|Δ\| vs native |
|---------|--------------------|
| qiskit.aer | 5.4e-15 |
| cirq.simulator | 2.2e-16 |
| pennylane.default_qubit | 1.5e-14 |

This lifts Grover search and general amplitude amplification beyond three qubits
cross-framework. The constituent amplification circuits for QAE are likewise
`grover_circuit_general`-capable.

### Documented remaining limitations (honest)

- **Dürr–Høyer** and **MLAE** remain native-only for the *full* algorithm: their
  loops are measurement-driven (adaptive thresholds / per-power sampling + classical
  MLE). The quantum amplification *sub-circuits* are now cross-framework, but the
  end-to-end adaptive/measurement loop is not a single portable circuit. Not
  classified as fully cross-framework.
- **QPE** remains specialized to the single-qubit model unitary; general
  controlled-unitary QPE is deferred.

## 2. Differentiation convergence

- **PennyLane adjoint** differentiation validated against parameter-shift and the
  native Rust parameter-shift gradient (QAOA ferromagnet):
  `native = parameter-shift = adjoint = 0.5529553018 / −2.1280750117` (agreement < 1e-6).
- Native Rust analytical gradient (parameter-shift) remains the independent
  reference; finite-difference cross-checks retained from M2.
- Differentiation method is selected by backend capability (PennyLane for
  adjoint; native/param-shift otherwise).

### Remaining (honest)

- Multi-observable Pauli-Hamiltonian gradients and quantum natural gradients:
  not yet wired as first-class native capabilities (SCAFFOLDED).

## 3. Acceptance

`cargo fmt --check` ✓ · `cargo clippy --workspace --all-targets -D warnings` ✓ ·
`cargo test --workspace` **92 passed** ✓ · live suite (6 tests incl. Grover-n4 and
adjoint) ✓ · no M0–M4 regressions.
