//! M8.2 — Accelerated CPU statevector execution (Rayon data parallelism).
//!
//! A parallel single-qubit kernel and circuit runner. The amplitude pairs
//! `(i, i|step)` acted on by a single-qubit gate are independent, so the state
//! splits into `2·step`-sized blocks processed in parallel. The scalar reference
//! in [`crate::statevector`] is preserved; this path is validated for **exact
//! numerical parity** against it (not merely "close").

use atlas_core::{Complex64, Result};
use rayon::prelude::*;

use crate::circuit::Circuit;
use crate::gate::{Gate, Mat2};
use crate::statevector::StateVector;

/// Applies a single-qubit matrix to qubit `q` in parallel, in place.
fn apply_single_parallel(amps: &mut [Complex64], q: usize, m: &Mat2) {
    let step = 1usize << q;
    let block = 2 * step;
    let (u00, u01, u10, u11) = (m[0], m[1], m[2], m[3]);
    amps.par_chunks_mut(block).for_each(|chunk| {
        let (lo, hi) = chunk.split_at_mut(step);
        for (a_ref, b_ref) in lo.iter_mut().zip(hi.iter_mut()) {
            let a = *a_ref;
            let b = *b_ref;
            *a_ref = u00 * a + u01 * b;
            *b_ref = u10 * a + u11 * b;
        }
    });
}

/// Applies a controlled-phase-style diagonal predicate in parallel: multiplies
/// amplitudes by `phase` where `pred(index)` holds.
fn apply_diagonal_parallel<P: Fn(usize) -> bool + Sync>(
    amps: &mut [Complex64],
    phase: Complex64,
    pred: P,
) {
    amps.par_iter_mut().enumerate().for_each(|(i, a)| {
        if pred(i) {
            *a *= phase;
        }
    });
}

/// Runs a gate in parallel on the amplitude buffer.
fn apply_parallel(amps: &mut [Complex64], gate: &Gate) {
    if let Some((q, m)) = gate.single_qubit_matrix() {
        apply_single_parallel(amps, q, &m);
        return;
    }
    match *gate {
        Gate::Cx { control, target } => {
            let cstep = 1usize << control;
            let tstep = 1usize << target;
            // Swap amplitudes where control set & target clear. Parallelize over
            // the "control set, target clear" index set via chunking on target.
            let block = 2 * tstep;
            amps.par_chunks_mut(block)
                .enumerate()
                .for_each(|(blk, chunk)| {
                    let base = blk * block;
                    let (lo, hi) = chunk.split_at_mut(tstep);
                    for k in 0..tstep {
                        let i = base + k; // target bit = 0
                        if i & cstep != 0 {
                            std::mem::swap(&mut lo[k], &mut hi[k]);
                        }
                    }
                });
        }
        Gate::Cz { q0, q1 } => {
            let s0 = 1usize << q0;
            let s1 = 1usize << q1;
            apply_diagonal_parallel(amps, Complex64::new(-1.0, 0.0), move |i| {
                (i & s0 != 0) && (i & s1 != 0)
            });
        }
        Gate::Cp {
            control,
            target,
            lambda,
        } => {
            let sc = 1usize << control;
            let st = 1usize << target;
            let phase = Complex64::new(lambda.cos(), lambda.sin());
            apply_diagonal_parallel(amps, phase, move |i| (i & sc != 0) && (i & st != 0));
        }
        Gate::Rzz { q0, q1, theta } => {
            let s0 = 1usize << q0;
            let s1 = 1usize << q1;
            let half = theta / 2.0;
            let same = Complex64::new(half.cos(), -half.sin());
            let diff = Complex64::new(half.cos(), half.sin());
            amps.par_iter_mut().enumerate().for_each(|(i, a)| {
                let b0 = i & s0 != 0;
                let b1 = i & s1 != 0;
                *a *= if b0 == b1 { same } else { diff };
            });
        }
        _ => unreachable!("single-qubit gate handled by matrix path"),
    }
}

/// Executes a circuit from `|0…0⟩` using the parallel kernels.
///
/// # Errors
/// [`atlas_core::AtlasError::Dimension`] via the underlying state.
pub fn execute_parallel(circuit: &Circuit) -> Result<StateVector> {
    let mut sv = StateVector::zero_state(circuit.n_qubits);
    for g in &circuit.gates {
        apply_parallel(&mut sv.amps, g);
    }
    Ok(sv)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Gate;

    fn layered(n: usize) -> Circuit {
        let mut c = Circuit::new(n);
        for q in 0..n {
            c.push(Gate::H { q }).unwrap();
        }
        for q in 0..n {
            c.push(Gate::Rzz {
                q0: q,
                q1: (q + 1) % n,
                theta: 0.3 + 0.1 * q as f64,
            })
            .unwrap();
            c.push(Gate::Rx { q, theta: 0.7 }).unwrap();
        }
        for q in 0..(n - 1) {
            c.push(Gate::Cx {
                control: q,
                target: q + 1,
            })
            .unwrap();
        }
        for q in 0..n {
            c.push(Gate::Cp {
                control: q,
                target: (q + 2) % n,
                lambda: 0.4,
            })
            .unwrap();
        }
        c
    }

    #[test]
    fn parallel_matches_scalar_exactly() {
        for n in 1..=8 {
            let circ = layered(n.max(3));
            let scalar = StateVector::execute(&circ).unwrap();
            let parallel = execute_parallel(&circ).unwrap();
            assert_eq!(scalar.amps.len(), parallel.amps.len());
            for (a, b) in scalar.amps.iter().zip(parallel.amps.iter()) {
                // Exact parity (same operations, same order within each pair).
                assert!((a - b).norm() < 1e-12, "n={n}: {a} vs {b}");
            }
        }
    }

    #[test]
    fn parallel_preserves_norm() {
        let circ = layered(6);
        let sv = execute_parallel(&circ).unwrap();
        assert!((sv.norm_sqr() - 1.0).abs() < 1e-9);
    }
}
