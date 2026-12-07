//! Criterion benchmark for statevector simulation throughput.

use atlas_quantum::{Circuit, Gate, StateVector};
use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};

/// A deterministic layered circuit: H on all qubits, a ring of Rzz, RX mixer.
fn layered_circuit(n: usize, layers: usize) -> Circuit {
    let mut c = Circuit::new(n);
    for q in 0..n {
        c.push(Gate::H { q }).unwrap();
    }
    for l in 0..layers {
        let theta = 0.1 + 0.05 * l as f64;
        for q in 0..n {
            c.push(Gate::Rzz {
                q0: q,
                q1: (q + 1) % n,
                theta,
            })
            .unwrap();
        }
        for q in 0..n {
            c.push(Gate::Rx { q, theta: 0.3 }).unwrap();
        }
    }
    c
}

fn bench_execute(c: &mut Criterion) {
    let mut group = c.benchmark_group("statevector_execute");
    for n in [10usize, 14, 18] {
        let circ = layered_circuit(n, 3);
        group.bench_with_input(BenchmarkId::from_parameter(n), &circ, |b, circ| {
            b.iter(|| StateVector::execute(circ).unwrap());
        });
    }
    group.finish();
}

criterion_group!(benches, bench_execute);
criterion_main!(benches);
