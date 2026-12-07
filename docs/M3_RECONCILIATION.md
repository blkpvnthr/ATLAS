# ATLAS — M3 Independent Reconciliation Report

**Date:** 2026-12-07 · **Host:** aarch64-apple-darwin, Rust 1.100.1, Python 3.11.8.
**Purpose:** Independently verify the M0–M3 foundation before M4, reproducing material claims rather than trusting the prior implementation report.

## 1. Repository & checkpoint integrity

| Check | Result |
|-------|--------|
| Branch | `m0-m3-foundation` |
| HEAD commit | `8cd2470d3a18ce82f04610b2e330e3cf6b7d04b6` (matches report `8cd2470`) |
| Tag `atlas-m0-baseline` | → `3944565` (original empty first commit) ✓ |
| Tag `atlas-m3-checkpoint` | → `8cd2470` (= HEAD) ✓ |
| Working tree | CLEAN |
| Workspace crates | 10 present |

## 2. Re-executed acceptance (from clean)

| Gate | Result |
|------|--------|
| `cargo fmt --all --check` | clean |
| `cargo clippy --workspace --all-targets -- -D warnings` | clean (exit 0) |
| `cargo test --workspace` | **63 passed, 0 failed** |
| Live `bridge_live` (Qiskit/Cirq/PennyLane) | **3 passed, 0 failed** (8.5 s) |

## 3. Independently reproduced numerical claims

Fresh `atlas` CLI run (depth 2):

| Claim | Reported | Reproduced |
|-------|----------|-----------|
| Selected backend | qiskit.aer | qiskit.aer ✓ |
| Min fidelity (exact backends) vs native | 1.0 | 1.000000000000 ✓ |
| Max ⟨H⟩ deviation (exact backends) | 6.5e-13 | 6.54e-13 ✓ |
| PennyLane vs native gradient deviation | 2.5e-11 | 2.48e-11 ✓ |
| Cross-framework consistent | true | true ✓ |
| QAOA matches classical utility | true | true ✓ |
| Deterministic replay | true | true ✓ |

## 4. Operational adapter & environment checks

- All six backends callable by the Rust runtime via the subprocess contract: `rust.statevector`, `qiskit.aer`, `cirq.simulator`, `cirq.qsim`, `pennylane.default_qubit`, `pennylane.lightning_qubit`.
- Dependency versions match `python/requirements.lock.txt`: Qiskit 2.6.3, Cirq 1.7.0, PennyLane 0.45.1, qsimcirq 0.22.1, NumPy 2.4.6.
- Q-sphere harness (`artifacts/qsphere.html`): 7 qubits, 3 real amplitude frames (128 nonzero amplitudes each) — genuine recorded state, not decorative.
- Provenance audit: every event carries `"physical": false`; only the six simulator backends appear. **No paid or physical quantum execution occurred.**

## 5. Verdict

The M0–M3 foundation is **independently verified and reproducible**. Proceeding to M4 on a new branch `m4-algorithms` cut from `atlas-m3-checkpoint`; the `m0-m3-foundation` branch and both tags are preserved untouched.
