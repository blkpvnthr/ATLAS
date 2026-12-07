# ATLAS — Scientific Reproducibility Package

## 1. Environment

| Component | Version / value |
|-----------|-----------------|
| Host | aarch64-apple-darwin (macOS ARM64, 18 cores) |
| Rust | 1.100.1 (pinned via `rust-toolchain.toml`) |
| Python | 3.11.8 (isolated venv at `.venv/`) |
| Quantum frameworks | PennyLane 0.45.1, Qiskit 2.6.3, qiskit-aer 0.18.4, Cirq 1.7.0, qsimcirq 0.22.1 |
| Numerics | NumPy 2.4.6, SciPy 1.17.1 |

- Rust dependency lock: `Cargo.lock` (committed).
- Python dependency lock: `python/requirements.lock.txt` (78 pinned packages, `pip freeze`).

## 2. One-command reproduction

```bash
# 1. Rust toolchain (if absent): https://rustup.rs
# 2. Python quantum environment:
python3 -m venv .venv
.venv/bin/python -m pip install -r python/requirements.lock.txt   # exact, or python/requirements.txt for latest

# 3. Hermetic Rust acceptance (no Python needed):
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace

# 4. Live multi-framework integration tests:
ATLAS_BRIDGE_PYTHON="$PWD/.venv/bin/python" ATLAS_BRIDGE_DIR="$PWD/python" \
  cargo test -p atlas-interop --test bridge_live -- --test-threads=1

# 5. End-to-end workload (auto-detects .venv + python/):
cargo run -p atlas-cli --release -- --depth 2
#   → artifacts/{events.jsonl, experiment.json, report.json, qsphere.html}
#   Add --native-only to run without any framework.

# 6. Benchmarks:
cargo bench --workspace

# 7. M4 multi-algorithm demonstration (native reference for all 7 families):
cargo run -p atlas-cli --release -- algorithms
#   → artifacts/{algorithms.json, algorithms_qsphere.html}

# 8. Cross-framework QFT/QPE (live):
ATLAS_BRIDGE_PYTHON="$PWD/.venv/bin/python" ATLAS_BRIDGE_DIR="$PWD/python" \
  cargo test -p atlas-interop --test bridge_live qft_and_qpe -- --nocapture
```

## 3. Determinism

- Native QAOA (Nelder–Mead) and all gradients are RNG-free → bit-reproducible.
- Simulated annealing uses a seeded `ChaCha20Rng` (seed in `SimulatedAnnealing`).
- Experiment telemetry is emitted in deterministic mode (no wall clock); `serde_json` `float_roundtrip` guarantees byte-exact f64 persistence.
- `deterministic replay verified: true` is asserted at the end of every CLI run.

## 4. Provenance artifacts (produced per run)

| File | Contents |
|------|----------|
| `artifacts/events.jsonl` | Full ordered Observatory event stream (JSONL) |
| `artifacts/experiment.json` | Experiment record: metadata (id, seed, engine version) + events |
| `artifacts/report.json` | Structured `WorkloadReport` (problem, backends, verification, candidates, classical reference) |
| `artifacts/qsphere.html` | Standalone Q-sphere validation harness (real amplitude frames) |

## 5. Scientific integrity notes

- Every emitted quantum state originates from an actual simulation; framework results carry that framework's provenance and are never substituted by native Rust states without labeling.
- All negative/limited results are retained (see `VERIFICATION.md §7`): single-precision qsim deviations, unavailable GPU devices, QAOA low-depth optimality limits.
- Framework agreement is reported as numerical cross-validation only — **not** as evidence of physical quantum advantage.
- No paid, physical, or production quantum resources were used; execution is simulation/recommendation only.
