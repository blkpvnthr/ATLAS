# ATLAS — Quantum Observatory Event Specification

**Contract version:** 1 (`atlas_observatory::event::SCHEMA_VERSION`).
**Transport:** bounded asynchronous telemetry bus (`atlas_observatory::bus`) with backpressure + cancellation.
**Persistence:** JSONL (one event per line) + whole-experiment JSON (`atlas-experiment`).

These are the backend contracts a future GLACIAL frontend (and the signature 3-D Q-sphere) consumes. No production frontend is built this cycle; an isolated validation harness (`artifacts/qsphere.html`) renders the real amplitude frames.

## 1. Envelope

```json
{
  "schema_version": 1,
  "sequence": 1058,
  "wall_clock_ns": null,
  "payload": { "kind": "...", ... }
}
```

- `sequence` — monotonic, the **deterministic ordering key** (used by replay).
- `wall_clock_ns` — optional; `null` in deterministic mode; **excluded** from replay equality (`replay_eq`).
- `payload.kind` — discriminates the variant (serde `tag = "kind"`, snake_case).

## 2. Payload variants

| `kind` | Fields | Meaning |
|--------|--------|---------|
| `simulation_metadata` | representation, precision, n_qubits, exact | Representation & accuracy of the active simulation |
| `algorithm_selected` | algorithm, rationale, n_qubits | An algorithm was chosen for a workload |
| `algorithm_transition` | from, to | ATLAS switched algorithms (drives visualization adaptation) |
| `circuit_defined` | circuit (canonical IR) | A circuit was compiled |
| `parameter_update` | iteration, params | Variational parameters updated (γ/β) |
| `basis_probabilities` | probabilities[] | Per-basis-state measurement probabilities |
| `amplitudes` | real[], imag[], relative_phases[] | Complex amplitudes + relative phases (drives the Q-sphere) |
| `entanglement_metrics` | partition[], entropy_bits | Von Neumann entropy of a subsystem |
| `hamiltonian_expectation` | value | ⟨ψ|H|ψ⟩ |
| `optimization_convergence` | iteration, best_value | Convergence tracking |
| `resource_limit` | resource, required_bytes, budget_bytes | Digital twin rejected a circuit |
| `state_snapshot_ref` | snapshot_id, n_qubits | Reference to a persisted state snapshot |
| `replay_marker` | note | Boundary marker for replayed executions |
| `provenance` | simulated, physical, backend | Explicit simulated-vs-physical + backend identity |

## 3. Differentiation / optimization telemetry (amendment §7, §8)

The workload additionally surfaces, from **genuine computations**:

- `parameter_update` + `optimization_convergence` per outer iteration → **objective convergence** and **parameter optimization history**.
- Native + PennyLane gradient records in the workload report → **quantum gradients**, **gradient norms**, **differentiation-method provenance**.
- `entanglement_metrics` per QAOA layer → **entanglement evolution**.
- `provenance` per backend execution → **framework + differentiation-method identification**, and the explicit simulated-vs-digital-twin distinction (framework results carry that framework's provenance; native optimization-trace states are tagged `rust`).

## 4. Automatic adaptation

The event stream carries `algorithm_selected`/`algorithm_transition`, `circuit_defined`, `simulation_metadata`, and per-backend `provenance`, so a consumer can automatically adapt to a change in **algorithm, execution framework, simulation representation, circuit architecture, parameters, and differentiation method** — the required Observatory adaptivity, without the frontend re-querying ATLAS.

## 5. Determinism guarantee

Given identical inputs and seeds, the emitted `(sequence, payload)` stream is byte-identical across runs (modulo `wall_clock_ns`). Verified by `atlas-experiment::replay_equivalent` on the persisted JSONL and demonstrated by the CLI's `deterministic replay verified: true`.

## 5a. M4 algorithm visualization profiles

Each registered algorithm carries a `viz_profile` so a consumer adapts automatically to the active algorithm (M4 §8). The multi-algorithm harness (`atlas algorithms` → `artifacts/algorithms_qsphere.html`) renders, from genuine runtime data:

| Profile | Primary encoding |
|---------|------------------|
| `qaoa` | Hamiltonian energy + optimization convergence + Q-sphere |
| `grover` | marked-state amplification (probability histogram) |
| `qft` | transformed-state amplitudes + Q-sphere |
| `qpe` | eigenphase probability distribution |
| `minimum_finding` | candidate value landscape + incumbent |
| `amplitude_estimation` | probability estimate vs Monte Carlo |
| `vqe` | energy minimization + entanglement + Q-sphere |

## 6. Visualization harness (validation only)

`artifacts/qsphere.html` is a standalone (no external assets) animated 3-D Q-sphere: basis states positioned by Hamming weight/index, sized by probability, hued by relative phase, scrubbable per QAOA layer. It is driven solely by recorded `amplitudes`/`entanglement_metrics`/`hamiltonian_expectation` events — no fabricated or decorative state. This validates the backend contract; it is **not** the production GLACIAL frontend.
