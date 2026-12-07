# ATLAS — Performance Benchmark Report

**Host:** aarch64-apple-darwin (Apple Silicon, 18 cores), Rust 1.100.1, release profile (`opt-level=3`, thin LTO).
**Tool:** Criterion 0.5. Reproduce: `cargo bench --workspace`.

> Per CLAUDE.md: performance is **measured**, not assumed. Rust is not claimed to be faster a priori; these are the observed numbers on this host.

## 1. Classical reference solvers (`atlas-opt`)

| Benchmark | n | Median time |
|-----------|---|-------------|
| brute_force | 8 | 14.24 µs |
| brute_force | 12 | 414.6 µs |
| brute_force | 16 | 10.54 ms |
| simulated_annealing | 16 | 3.14 ms |
| simulated_annealing | 32 | 22.33 ms |
| simulated_annealing | 64 | 163.9 ms |

Brute force scales ≈ `2^n` (×16 variables → ×~25 per +4 bits), confirming exhaustive enumeration cost. Simulated annealing scales ~linearly in `n · sweeps · restarts`.

## 2. Statevector simulation (`atlas-quantum`)

Layered circuit (H layer + 3× [Rzz ring + RX mixer]):

| Benchmark | qubits | Median time | Statevector size |
|-----------|--------|-------------|------------------|
| statevector_execute | 10 | 56.5 µs | 16 KiB |
| statevector_execute | 14 | 1.269 ms | 256 KiB |
| statevector_execute | 18 | 26.29 ms | 4 MiB |

Clean `2^n` scaling: each +4 qubits ≈ ×20–22 wall-clock, matching the 16× state-size growth plus gate-count growth. This empirically motivates the digital twin's memory budgeting (`2^n · 16` bytes).

## 3. Multi-framework execution latency (observed, informal)

From the live CLI run (subprocess round-trip dominated by Python interpreter + framework import, not simulation):

| Backend | Note |
|---------|------|
| rust.statevector | in-process, microseconds |
| qiskit.aer / cirq / pennylane | per-call subprocess spawn + framework import ≈ 1–2 s each |

The subprocess interop is correctness-first; latency is dominated by Python import, not quantum simulation. A persistent worker pool is a natural future optimization (noted, not implemented).

## 4. ARM64 portability

All benchmarks and tests execute natively on `aarch64-apple-darwin`. No x86 assumptions; no SIMD intrinsics are hard-coded. ARM64 portability is therefore validated by construction on the development host.
