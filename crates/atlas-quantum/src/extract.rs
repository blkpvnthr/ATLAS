//! Intermediate quantum-state extraction.
//!
//! These functions read genuine quantities from a simulated [`StateVector`]:
//! basis-state probabilities, complex amplitudes and relative phases, reduced
//! density matrices (partial trace), and von Neumann entanglement entropy.
//! Everything here is derived from the actual amplitudes — nothing fabricated.

use atlas_core::Complex64;

use crate::linalg::hermitian_eigenvalues;
use crate::statevector::StateVector;

/// Per-basis-state measurement probabilities `|amp_i|²`.
#[must_use]
pub fn probabilities(sv: &StateVector) -> Vec<f64> {
    sv.amps.iter().map(|a| a.norm_sqr()).collect()
}

/// Complex amplitudes (cloned).
#[must_use]
pub fn amplitudes(sv: &StateVector) -> Vec<Complex64> {
    sv.amps.clone()
}

/// Phases `arg(amp_i)` of each amplitude, in radians `(-π, π]`.
#[must_use]
pub fn phases(sv: &StateVector) -> Vec<f64> {
    sv.amps.iter().map(|a| a.arg()).collect()
}

/// Relative phases with respect to a reference basis state.
///
/// For each amplitude with non-negligible magnitude, returns
/// `arg(amp_i) - arg(amp_ref)` wrapped to `(-π, π]`. Amplitudes with magnitude
/// below `mag_tol` get `None` (phase undefined). If the reference amplitude is
/// itself negligible, all entries are `None`.
#[must_use]
pub fn relative_phases(sv: &StateVector, reference: usize, mag_tol: f64) -> Vec<Option<f64>> {
    let ref_amp = sv
        .amps
        .get(reference)
        .copied()
        .unwrap_or(Complex64::new(0.0, 0.0));
    if ref_amp.norm() < mag_tol {
        return vec![None; sv.amps.len()];
    }
    let ref_phase = ref_amp.arg();
    sv.amps
        .iter()
        .map(|a| {
            if a.norm() < mag_tol {
                None
            } else {
                Some(wrap_pi(a.arg() - ref_phase))
            }
        })
        .collect()
}

fn wrap_pi(mut x: f64) -> f64 {
    use std::f64::consts::PI;
    while x > PI {
        x -= 2.0 * PI;
    }
    while x <= -PI {
        x += 2.0 * PI;
    }
    x
}

/// The reduced density matrix of a subsystem, obtained by tracing out the
/// complement.
///
/// `subsystem` is a list of qubit indices (order defines the row/column basis:
/// the k-th element is bit k of the subsystem index). Returns a row-major
/// `2^|A| × 2^|A|` Hermitian matrix.
#[must_use]
pub fn reduced_density_matrix(sv: &StateVector, subsystem: &[usize]) -> Vec<Complex64> {
    let n = sv.n;
    let a_qubits: Vec<usize> = subsystem.to_vec();
    let b_qubits: Vec<usize> = (0..n).filter(|q| !a_qubits.contains(q)).collect();
    let da = 1usize << a_qubits.len();
    let db = 1usize << b_qubits.len();

    // Precompute the full index contribution for subsystem bit-pattern `a` and
    // complement bit-pattern `b`.
    let full_index = |a: usize, b: usize| -> usize {
        let mut idx = 0usize;
        for (k, &q) in a_qubits.iter().enumerate() {
            if (a >> k) & 1 == 1 {
                idx |= 1 << q;
            }
        }
        for (k, &q) in b_qubits.iter().enumerate() {
            if (b >> k) & 1 == 1 {
                idx |= 1 << q;
            }
        }
        idx
    };

    let mut rho = vec![Complex64::new(0.0, 0.0); da * da];
    for b in 0..db {
        for a1 in 0..da {
            let amp1 = sv.amps[full_index(a1, b)];
            if amp1.norm_sqr() == 0.0 {
                continue;
            }
            for a2 in 0..da {
                let amp2 = sv.amps[full_index(a2, b)];
                rho[a1 * da + a2] += amp1 * amp2.conj();
            }
        }
    }
    rho
}

/// Von Neumann entropy (in bits) of a density matrix given as a row-major
/// `dim × dim` Hermitian buffer: `S = -Σ λ_i log2 λ_i`.
#[must_use]
pub fn von_neumann_entropy(rho: &[Complex64], dim: usize) -> f64 {
    let eig = hermitian_eigenvalues(rho, dim);
    let mut s = 0.0;
    for &lambda in &eig {
        // Numerical noise can produce tiny negative eigenvalues; clamp.
        if lambda > 1e-12 {
            s -= lambda * lambda.log2();
        }
    }
    s
}

/// Entanglement entropy (in bits) between `subsystem` and its complement,
/// i.e. the von Neumann entropy of the reduced density matrix of `subsystem`.
#[must_use]
pub fn entanglement_entropy(sv: &StateVector, subsystem: &[usize]) -> f64 {
    let dim = 1usize << subsystem.len();
    let rho = reduced_density_matrix(sv, subsystem);
    von_neumann_entropy(&rho, dim)
}
