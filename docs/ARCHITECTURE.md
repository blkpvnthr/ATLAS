# ATLAS — Canonical Architecture Specification

**Status:** Authoritative for the M0–M3 foundational cycle.
**Precedence:** Rust-native amendment governs structure; original directive governs scientific rigor.

## 1. Principles

1. **Rust-native core.** All numerical/scientific computation is Rust. Python is permitted *only* for independent external verification, never in the execution path.
2. **Contracts before implementations.** Optimization problems, quantum algorithms, and backends are expressed as traits so implementations are swappable and independently testable.
3. **Falsification-first.** Every quantum result is checked against an independent classical reference. No result is "complete" until it survives numerical verification.
4. **Determinism & provenance.** Given identical inputs and seeds, an experiment produces a byte-identical event payload sequence (modulo wall-clock), enabling deterministic replay.
5. **Simulation honesty.** Every emitted state is computed from the actual statevector. No fabricated or decorative state. Provenance explicitly marks `simulated` vs `physical`.

## 2. Workspace layout

```
ATLAS/
├── Cargo.toml                  # virtual workspace manifest
├── rust-toolchain.toml         # pinned stable toolchain
├── crates/
│   ├── atlas-core/             # M1: shared types, Complex alias, errors, OptimizationProblem contract, constraints
│   ├── atlas-opt/              # M1: QUBO, Ising, QUBO↔Ising transform, penalty encoding, classical solvers, feasibility
│   ├── atlas-quantum/          # M2: circuit IR, gates, statevector sim, in-place kernels, state extraction, RDM, entropy, Hamiltonian + expectation
│   ├── atlas-algorithms/       # M4(min): Backend contract, QAOA, parameter-shift gradients, optimizers
│   ├── atlas-interop/          # Canonical multi-framework execution interface (native + subprocess)
│   ├── atlas-twin/             # M3: resource-aware quantum digital twin (memory budget, resource-limit events)
│   ├── atlas-observatory/      # M3: versioned event contracts + bounded async telemetry bus (backpressure, cancellation)
│   ├── atlas-experiment/       # M3: provenance persistence (JSONL) + deterministic replay
│   ├── atlas-workload/         # Phase 3: constrained memory-allocation end-to-end workload
│   └── atlas-cli/              # binary: demo runner + Observatory event-stream export + visualization harness data
├── python/                     # isolated Python bridge (atlas_bridge): Qiskit/Cirq/PennyLane adapters + worker
└── docs/                       # assessment, architecture, ledger, reports, event spec, reproducibility
```

### Dependency graph (acyclic)

```
atlas-core ──┬─> atlas-opt ───────────┐
             │                        │
             └─> atlas-quantum ─┬──────┼─> atlas-algorithms ─┐
                                │      │                     │
          atlas-observatory <───┘      │   atlas-twin <──────┤
                   ^                    │        ^           │
                   └──── atlas-experiment│        │           │
                               ^         │        │           │
                               └─────────┴── atlas-workload ──┘
                                                  ^
                                            atlas-cli
```

## 3. Conventions (critical for correctness)

- **Numeric type:** `Complex64` (`num_complex::Complex<f64>`), exact IEEE-754 double precision.
- **Qubit indexing:** little-endian. Qubit `q` corresponds to bit `q` of the basis-state index; `index = Σ bit_q · 2^q`. Qubit 0 is the least-significant bit.
- **Z eigenvalue convention:** `Z|0⟩ = +|0⟩`, `Z|1⟩ = −|1⟩`.
- **Spin ↔ bit ↔ QUBO variable:** spin `s = 1 − 2x`, so `x=0 ↔ s=+1 ↔ bit 0`, `x=1 ↔ s=−1 ↔ bit 1`. Therefore **QUBO variable xᵢ equals the measured bit of qubit i** — minimizing the QUBO is exactly finding the ground state of the Ising Hamiltonian `H = Σ hᵢ Zᵢ + Σ Jᵢⱼ ZᵢZⱼ (+ offset)`.
- **Statevector memory:** `2ⁿ · 16` bytes. The digital twin enforces a byte budget from this.

## 4. QUBO ↔ Ising transformation (authoritative derivation)

QUBO: `f(x) = Σᵢ aᵢ xᵢ + Σ_{i<j} bᵢⱼ xᵢxⱼ + c`, `x ∈ {0,1}ⁿ`.
Substitute `xᵢ = (1 − sᵢ)/2`:

- `hᵢ = −aᵢ/2 − (1/4) Σ_{pairs p containing i} b_p`
- `Jᵢⱼ = bᵢⱼ / 4`   (for `i<j`)
- `offset = c + Σᵢ aᵢ/2 + Σ_{i<j} bᵢⱼ/4`

Invariant (property-tested): for corresponding `x` and `s`, `f_QUBO(x) == E_Ising(s)` exactly.

## 5. QAOA construction (minimal validated path)

- Initial state `|+⟩^⊗n` (H on all qubits).
- Layer `l` of depth `p`: cost unitary `e^{−iγₗH_C}` then mixer `e^{−iβₗ Σ Xᵢ}`.
- Cost unitary built from **real gates** exercising the kernels: `RZ(2γhᵢ)` per qubit, `RZZ(2γJᵢⱼ) = CX·RZ(2γJᵢⱼ)·CX` per coupled pair. (`RZ(θ)=e^{−iθZ/2}`.)
- Mixer: `RX(2βₗ)` per qubit.
- Classical outer loop: **deterministic** optimizer (grid seed → Nelder–Mead) minimizing `⟨H_C⟩`. No RNG → reproducible.
- Verification: QAOA-recovered bitstring energy compared against brute-force ground truth.

## 6. Observatory event contract (M3 / Phase 4 backend)

Versioned, serde-serializable envelope `{ schema_version, sequence, wall_clock_ns?, kind, payload }`. Payload variants: algorithm selection/transition, circuit definition, parameter update, basis probabilities, amplitudes+relative phases, entanglement metrics, Hamiltonian expectation, optimization convergence, simulation metadata, resource-limit, state-snapshot reference, replay marker, execution provenance (simulated vs physical). See `OBSERVATORY_EVENTS.md`. `sequence` (monotonic) is the deterministic ordering key; `wall_clock_ns` is informational and excluded from replay-equality checks.

## 7. Telemetry bus (M3)

Tokio bounded `mpsc` channel (capacity = budget). Producers `await` on a full channel (**backpressure**). A `CancellationToken`-style shutdown drains/stops the consumer deterministically. Tests assert backpressure (bounded capacity honored) and clean cancellation.

## 8. Acceptance harness

`scripts/accept.sh` runs: `cargo fmt --check`, `cargo clippy -D warnings`, `cargo test` (unit + property + integration), `cargo bench --no-run` (compile-check benches), and records outputs into `docs/`. ARM64 is the native host.

## 9. Multi-framework execution layer (PennyLane/Qiskit/Cirq amendment)

Qiskit, Cirq, and PennyLane are **operational backends**, not just verification harnesses. The Rust runtime retains ownership of orchestration, resource budgets, selection policy, convergence criteria, and verification; Python owns only framework SDK interop.

- **Canonical interface** (`atlas-interop`): one `QuantumExecutor` trait; one request/response contract (`protocol`) that serializes to the JSON the Python worker consumes. The canonical circuit IR is `atlas_quantum::Circuit` — a single representation shared by every backend.
- **Transport**: the Rust runtime spawns `python -m atlas_bridge.worker` and exchanges one JSON request/response per call (stdin→stdout), with a timeout for cancellation and `max_qubits` for resource limits. Framework dependencies stay isolated in the venv.
- **Backend identities**: `rust.statevector`, `qiskit.aer`, `cirq.simulator`, `cirq.qsim`, `pennylane.default_qubit`, `pennylane.lightning_qubit`.
- **Normalization**: Qiskit is little-endian (identity); Cirq and PennyLane are big-endian (wire 0 = MSB) and are reindexed to ATLAS little-endian; `rzz` is decomposed to `cx·rz·cx` uniformly so gate semantics are unambiguous across frameworks; cross-framework comparison uses global-phase-invariant fidelity.
- **Autonomous selection** (`registry`): deterministic policy over discovered capabilities. External frameworks are **preferred** when available (Rust is the guaranteed fallback and independent reference — not the hard-coded primary); gradient requirements route to PennyLane.
- **Differentiation**: native Rust parameter-shift is the independent reference; PennyLane provides operational parameter-shift/adjoint gradients. The two are cross-verified (≈2.5e-11 agreement).

## 11. Algorithm layer (M4)

`atlas-algorithms` hosts a canonical **algorithm registry** (`registry`) describing seven families with rich metadata and explicit maturity, plus deterministic **workload characterization + selection** that routes a workload class to an algorithm (and declines to force quantum onto classically-preferable workloads). Implemented families: QAOA (combinatorial opt.), Grover (search), QFT (spectral), QPE (eigenphase), Dürr–Høyer (minimum finding), QAE/MLAE (probability estimation), VQE (ground state). Gate-based algorithms (QAOA/QFT/QPE/Grover n≤3/VQE ansatz) emit the canonical `Circuit` and execute across all backends; the controlled-phase `cp` gate was added to the IR and every adapter. A general Pauli-string Hamiltonian (`atlas_quantum::pauli`) backs VQE/QPE observables with an exact dense-diagonalization reference. See `docs/M4_REPORT.md`.

## 10. Explicitly out of scope this cycle

- Production GLACIAL frontend (only an isolated validation harness is produced).
- Paid/physical quantum execution (simulation + recommendation mode only).
- Full M4 algorithm milestone (only a minimal validated QAOA path).
- M5–M8.
