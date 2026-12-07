//! Criterion benchmarks for M4 algorithm construction + native execution.

use atlas_algorithms::grover::{grover_search, optimal_iterations};
use atlas_algorithms::qft::qft_circuit;
use atlas_algorithms::qpe::estimate_phase;
use atlas_algorithms::vqe::Vqe;
use atlas_quantum::{Pauli, PauliHamiltonian, PauliTerm, StateVector};
use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};

fn bench_qft(c: &mut Criterion) {
    let mut g = c.benchmark_group("qft_execute");
    for n in [6usize, 9, 12] {
        let circ = qft_circuit(n);
        g.bench_with_input(BenchmarkId::from_parameter(n), &circ, |b, circ| {
            b.iter(|| StateVector::execute(circ).unwrap());
        });
    }
    g.finish();
}

fn bench_qpe(c: &mut Criterion) {
    let mut g = c.benchmark_group("qpe_estimate");
    for t in [4usize, 6, 8] {
        g.bench_with_input(BenchmarkId::from_parameter(t), &t, |b, &t| {
            b.iter(|| estimate_phase(t, 0.3));
        });
    }
    g.finish();
}

fn bench_grover(c: &mut Criterion) {
    let mut g = c.benchmark_group("grover_search");
    for n in [8usize, 10, 12] {
        let k = optimal_iterations(n, 1);
        g.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, &n| {
            b.iter(|| grover_search(n, &[1], k));
        });
    }
    g.finish();
}

fn bench_vqe(c: &mut Criterion) {
    let h = PauliHamiltonian::new(
        2,
        vec![
            PauliTerm::new(-1.0, vec![(0, Pauli::Z), (1, Pauli::Z)]),
            PauliTerm::new(-1.0, vec![(0, Pauli::X)]),
            PauliTerm::new(-1.0, vec![(1, Pauli::X)]),
        ],
    );
    c.bench_function("vqe_2q_tfim", |b| {
        b.iter(|| {
            Vqe {
                restarts: 1,
                max_iters: 200,
                ..Default::default()
            }
            .run(&h)
        });
    });
}

criterion_group!(benches, bench_qft, bench_qpe, bench_grover, bench_vqe);
criterion_main!(benches);
