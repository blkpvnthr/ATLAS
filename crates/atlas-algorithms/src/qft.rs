//! Quantum Fourier Transform (M4.3).
//!
//! Builds the QFT and inverse-QFT as gate circuits (Hadamard + controlled-phase
//! `Cp` + SWAPs), so they execute across all backends. Convention is fixed and
//! validated against an explicitly constructed discrete Fourier transform
//! matrix (little-endian integer encoding): the circuit implements
//! `QFT|x⟩ = (1/√N) Σ_y e^{2πi·x·y/N} |y⟩`, with final SWAPs restoring standard
//! bit order.

use atlas_core::Complex64;
use atlas_quantum::{Circuit, Gate, StateVector};
use std::f64::consts::PI;

/// Appends a SWAP(a,b) as three CX gates.
fn push_swap(c: &mut Circuit, a: usize, b: usize) {
    if a == b {
        return;
    }
    c.push(Gate::Cx {
        control: a,
        target: b,
    })
    .expect("valid");
    c.push(Gate::Cx {
        control: b,
        target: a,
    })
    .expect("valid");
    c.push(Gate::Cx {
        control: a,
        target: b,
    })
    .expect("valid");
}

/// Builds the QFT circuit on `n` qubits.
#[must_use]
pub fn qft_circuit(n: usize) -> Circuit {
    let mut c = Circuit::new(n);
    // Apply to qubits from most significant (n-1) down to 0.
    for j in (0..n).rev() {
        c.push(Gate::H { q: j }).expect("valid");
        for k in 0..j {
            // Controlled phase π / 2^(j-k) from control k onto target j.
            let lambda = PI / (1u64 << (j - k)) as f64;
            c.push(Gate::Cp {
                control: k,
                target: j,
                lambda,
            })
            .expect("valid");
        }
    }
    // Reverse bit order.
    for i in 0..(n / 2) {
        push_swap(&mut c, i, n - 1 - i);
    }
    c
}

/// Builds the inverse QFT on `n` qubits (dagger of [`qft_circuit`]).
#[must_use]
pub fn inverse_qft_circuit(n: usize) -> Circuit {
    let mut c = Circuit::new(n);
    // Reverse of the forward circuit: swaps first, then inverted gate order
    // with negated phases.
    for i in 0..(n / 2) {
        push_swap(&mut c, i, n - 1 - i);
    }
    for j in 0..n {
        for k in (0..j).rev() {
            let lambda = -PI / (1u64 << (j - k)) as f64;
            c.push(Gate::Cp {
                control: k,
                target: j,
                lambda,
            })
            .expect("valid");
        }
        c.push(Gate::H { q: j }).expect("valid");
    }
    c
}

/// The DFT matrix (row-major `N×N`) under little-endian integer encoding:
/// `F[y·N + x] = (1/√N) e^{2πi·x·y/N}`.
#[must_use]
pub fn dft_matrix(n: usize) -> Vec<Complex64> {
    let dim = 1usize << n;
    let mut m = vec![Complex64::new(0.0, 0.0); dim * dim];
    let norm = 1.0 / (dim as f64).sqrt();
    for y in 0..dim {
        for x in 0..dim {
            let angle = 2.0 * PI * (x * y) as f64 / dim as f64;
            m[y * dim + x] = Complex64::new(norm * angle.cos(), norm * angle.sin());
        }
    }
    m
}

/// Builds the unitary implemented by a circuit by running it on every basis
/// state (column `x` = circuit applied to `|x⟩`). Row-major `N×N`.
#[must_use]
pub fn circuit_unitary(circuit: &Circuit) -> Vec<Complex64> {
    let dim = 1usize << circuit.n_qubits;
    let mut u = vec![Complex64::new(0.0, 0.0); dim * dim];
    for x in 0..dim {
        let mut sv = StateVector::zero_state(circuit.n_qubits);
        // Prepare |x⟩.
        let mut basis = vec![Complex64::new(0.0, 0.0); dim];
        basis[x] = Complex64::new(1.0, 0.0);
        sv.amps = basis;
        sv.run(circuit).expect("run");
        for (y, amp) in sv.amps.iter().enumerate() {
            u[y * dim + x] = *amp;
        }
    }
    u
}

#[cfg(test)]
mod tests {
    use super::*;

    fn max_abs_diff(a: &[Complex64], b: &[Complex64]) -> f64 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).norm())
            .fold(0.0, f64::max)
    }

    #[test]
    fn qft_matches_dft_matrix() {
        for n in 1..=4 {
            let u = circuit_unitary(&qft_circuit(n));
            let f = dft_matrix(n);
            let d = max_abs_diff(&u, &f);
            assert!(d < 1e-9, "n={n}: QFT vs DFT max|Δ|={d}");
        }
    }

    #[test]
    fn inverse_qft_is_inverse() {
        for n in 1..=4 {
            let mut c = qft_circuit(n);
            // Append inverse; result should be identity.
            for g in inverse_qft_circuit(n).gates {
                c.gates.push(g);
            }
            let u = circuit_unitary(&c);
            let dim = 1usize << n;
            for y in 0..dim {
                for x in 0..dim {
                    let expect = if x == y { 1.0 } else { 0.0 };
                    assert!(
                        (u[y * dim + x].norm() - expect).abs() < 1e-9,
                        "n={n} ({y},{x})"
                    );
                }
            }
        }
    }
}
