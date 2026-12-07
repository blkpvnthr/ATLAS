//! Criterion benchmark for classical reference solvers.

use atlas_opt::{BruteForce, ClassicalSolver, Qubo, SimulatedAnnealing};
use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};

/// Builds a deterministic dense QUBO of size `n` for benchmarking.
fn dense_qubo(n: usize) -> Qubo {
    let mut q = Qubo::zeros(n);
    for i in 0..n {
        // Deterministic pseudo-coefficients (no RNG → stable benches).
        q.add_linear(i, ((i * 7 % 11) as f64) - 5.0).unwrap();
        for j in (i + 1)..n {
            let v = (((i * 3 + j * 5) % 7) as f64) - 3.0;
            q.add_quadratic(i, j, v).unwrap();
        }
    }
    q
}

fn bench_brute_force(c: &mut Criterion) {
    let mut group = c.benchmark_group("brute_force");
    for n in [8usize, 12, 16] {
        let q = dense_qubo(n);
        let bf = BruteForce { max_vars: 24 };
        group.bench_with_input(BenchmarkId::from_parameter(n), &q, |b, q| {
            b.iter(|| bf.solve(q).unwrap());
        });
    }
    group.finish();
}

fn bench_annealing(c: &mut Criterion) {
    let mut group = c.benchmark_group("simulated_annealing");
    for n in [16usize, 32, 64] {
        let q = dense_qubo(n);
        let sa = SimulatedAnnealing {
            sweeps: 500,
            restarts: 2,
            ..Default::default()
        };
        group.bench_with_input(BenchmarkId::from_parameter(n), &q, |b, q| {
            b.iter(|| sa.solve(q).unwrap());
        });
    }
    group.finish();
}

criterion_group!(benches, bench_brute_force, bench_annealing);
criterion_main!(benches);
