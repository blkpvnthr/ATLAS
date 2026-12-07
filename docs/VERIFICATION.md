# ATLAS — Numerical Verification Report

**Host:** aarch64-apple-darwin, Rust 1.100.1, Python 3.11.8.
**Frameworks:** PennyLane 0.45.1, Qiskit 2.6.3 + Aer 0.18.4, Cirq 1.7.0 + qsimcirq 0.22.1, NumPy 2.4.6, SciPy 1.17.1.
**Reproduce:** `cargo test --workspace` (hermetic) and the live suite below.

All negative/limited results are retained (§7). Framework agreement is **not** claimed as evidence of physical quantum advantage.

## 1. Analytic and invariant checks (native Rust, `atlas-quantum`)

| Check | Tolerance | Result |
|-------|-----------|--------|
| Hadamard → uniform superposition | 1e-9 | PASS |
| Pauli-X flips qubit | 1e-12 | PASS |
| Little-endian indexing (X on q1 → index 2) | 1e-12 | PASS |
| Bell state amplitudes `(|00⟩+|11⟩)/√2` | 1e-9 | PASS |
| Bell single-qubit entanglement entropy = 1 bit | 1e-9 | PASS |
| Product state entanglement entropy = 0 | 1e-9 | PASS |
| RZ relative phase = θ | 1e-9 | PASS |
| RZZ == CX·RZ·CX decomposition | 1e-12 | PASS |
| Hamiltonian expectation on basis state = diagonal | 1e-12 | PASS |

## 2. Property-based invariants

| Property | Cases | Result |
|----------|-------|--------|
| QUBO↔Ising energy equivalence (all assignments) | 400 | PASS |
| Ising→QUBO round-trip | 400 | PASS |
| Statevector norm preserved under random circuits | 300 | PASS |
| Probabilities form a distribution (≥0, Σ=1) | 300 | PASS |
| Bipartition entropy symmetry S(A)=S(Ā) | 300 | PASS |

## 3. Differentiation verification

| Check | Reference | Max |Δ| | Result |
|-------|-----------|---------|--------|
| Parameter-shift vs central finite difference (per-gate) | finite diff (ε=1e-5) | < 1e-6 | PASS |
| Single RX gradient vs analytic `−sin θ` | closed form | < 1e-9 | PASS |
| QAOA (γ,β) gradient vs finite difference | finite diff | < 1e-5 | PASS |
| **PennyLane parameter-shift vs native Rust parameter-shift** | native Rust | **2.5e-11** | PASS |

The PennyLane↔Rust gradient agreement is the central cross-framework differentiation result: two independent parameter-shift implementations on two independent simulators agree to ~2.5e-11.

## 4. Cross-framework execution verification (live, CLI run)

Canonical QAOA circuit (7 qubits), expectation of the memory-allocation Ising `H_C`:

| Backend | ⟨H_C⟩ | Fidelity vs native | Class |
|---------|-------|--------------------|-------|
| rust.statevector | 165.905438 | 1.000000000000 | exact (reference) |
| qiskit.aer | 165.905438 | 1.000000000000 | exact |
| cirq.simulator | 165.905438 | 1.000000000000 | exact |
| pennylane.default_qubit | 165.905438 | 1.000000000000 | exact |
| pennylane.lightning_qubit | 165.905438 | 1.000000000000 | exact |
| cirq.qsim | 165.905407 | 1.000000052696 | **single precision** |

- Max ⟨H_C⟩ deviation among **exact** backends: **6.5e-13**.
- `cirq.qsim` deviation (single precision): **3.2e-5** on ⟨H⟩, fidelity 1.0000000527 — recorded as a precision caveat, not suppressed.

## 5. Solution verification vs independent classical reference

- Classical reference: exhaustive brute force over the extended QUBO.
- QAOA (depth 2) recommendation: `{cache-A, buffer-B, scratch-D}`, memory 6/6, utility **8.0**, feasible.
- Classical optimum: `{buffer-B, index-C}`, memory 6, utility **8.0**, feasible.
- Both achieve the optimal utility (8.0) via different feasible allocations — the knapsack has degenerate optima. Independent exhaustive check of the original knapsack confirms 8.0 is optimal (`classical_reference_is_the_true_optimum`).

## 6. Determinism & replay

- Deterministic replay of the full experiment event stream: **verified** (`events.jsonl` reload is replay-equivalent to the live stream, modulo wall-clock which is disabled). Requires `serde_json` `float_roundtrip` for byte-exact f64.
- Nelder–Mead and native gradients are RNG-free; simulated annealing is seeded (`ChaCha20`, seed recorded).

## 7. Retained negative / limited results

- **`cirq.qsim` is single precision** → ⟨H⟩ deviates 3.2e-5 and fidelity slightly exceeds 1 (float32 rounding). Retained; excluded from the strict exact-backend verdict.
- **GPU Lightning devices unavailable** (`lightning.gpu/kokkos/tensor` not importable; no CUDA) — probed and recorded in capabilities.
- **QAOA low-depth optimality not guaranteed**: depth-1 runs do not always concentrate probability on the optimum; depth-2 reaches optimal utility here but this is problem-specific, not a general guarantee.
- A subtle but real defect was found and fixed during verification: `std::fs::canonicalize` on the venv python symlink resolved to the base interpreter and silently lost venv site-packages (cirq/pennylane appeared "absent"). Fixed via lexical `std::path::absolute`. Retained here as a cross-language integration lesson.
