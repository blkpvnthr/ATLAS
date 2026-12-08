//! M5.1.5 — Experimental fidelity-based quantum kernel.
//!
//! Encodes a classical feature vector with a parameterized quantum feature map
//! and defines the kernel `K(x,y) = |⟨φ(x)|φ(y)⟩|²` (state fidelity). Provides
//! kernel-matrix construction, symmetry and positive-semidefinite validation
//! (within numerical tolerance), classical reference kernels (linear, RBF), and
//! a nearest-centroid classifier for controlled comparison on held-out data.
//!
//! Scientific honesty: this is an experimental capability. **No quantum
//! machine-learning advantage is claimed**; it is compared against classical
//! kernels on the same data, and it is not a dependency of any deterministic
//! engine.

use atlas_core::Complex64;
use atlas_quantum::linalg::jacobi_eigenvalues_symmetric;
use atlas_quantum::{Circuit, Gate, StateVector};

/// Builds a depth-`reps` angle-encoding feature map circuit for `features`.
/// One qubit per feature: `H`, then `Ry(π·xᵢ)`, with a CX entangling ring per
/// repetition (a ZZ-feature-map-style encoding).
#[must_use]
pub fn feature_map(features: &[f64], reps: usize) -> Circuit {
    let n = features.len();
    let mut c = Circuit::new(n);
    for _ in 0..reps.max(1) {
        for (q, &feat) in features.iter().enumerate() {
            c.push(Gate::H { q }).expect("valid");
            c.push(Gate::Ry {
                q,
                theta: std::f64::consts::PI * feat,
            })
            .expect("valid");
        }
        if n > 1 {
            for q in 0..n {
                c.push(Gate::Cx {
                    control: q,
                    target: (q + 1) % n,
                })
                .expect("valid");
            }
        }
    }
    c
}

/// The feature-map state `|φ(x)⟩`.
#[must_use]
pub fn feature_state(features: &[f64], reps: usize) -> StateVector {
    StateVector::execute(&feature_map(features, reps)).expect("feature map")
}

/// Fidelity quantum kernel `|⟨φ(x)|φ(y)⟩|²`.
#[must_use]
pub fn quantum_kernel(x: &[f64], y: &[f64], reps: usize) -> f64 {
    let sx = feature_state(x, reps);
    let sy = feature_state(y, reps);
    let overlap: Complex64 = sx
        .amps
        .iter()
        .zip(sy.amps.iter())
        .map(|(a, b)| a.conj() * b)
        .sum();
    overlap.norm_sqr()
}

/// Classical linear kernel `⟨x,y⟩`.
#[must_use]
pub fn linear_kernel(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y.iter()).map(|(a, b)| a * b).sum()
}

/// Classical RBF kernel `exp(-γ‖x−y‖²)`.
#[must_use]
pub fn rbf_kernel(x: &[f64], y: &[f64], gamma: f64) -> f64 {
    let d2: f64 = x.iter().zip(y.iter()).map(|(a, b)| (a - b).powi(2)).sum();
    (-gamma * d2).exp()
}

/// Builds the `m×m` kernel matrix for a dataset with a kernel closure.
#[must_use]
pub fn kernel_matrix<F: Fn(&[f64], &[f64]) -> f64>(data: &[Vec<f64>], k: F) -> Vec<f64> {
    let m = data.len();
    let mut mat = vec![0.0; m * m];
    for i in 0..m {
        for j in 0..m {
            mat[i * m + j] = k(&data[i], &data[j]);
        }
    }
    mat
}

/// Validates a kernel matrix is symmetric and PSD within `tol` (returns the
/// minimum eigenvalue, which must be `>= -tol`).
#[must_use]
pub fn validate_psd_symmetric(mat: &[f64], m: usize, tol: f64) -> (bool, bool, f64) {
    let mut symmetric = true;
    for i in 0..m {
        for j in 0..m {
            if (mat[i * m + j] - mat[j * m + i]).abs() > tol {
                symmetric = false;
            }
        }
    }
    let eig = jacobi_eigenvalues_symmetric(mat.to_vec(), m);
    let min_eig = eig.iter().copied().fold(f64::INFINITY, f64::min);
    (symmetric, min_eig >= -tol, min_eig)
}

/// Nearest-centroid classification accuracy in kernel space on held-out data.
/// Labels are `bool` (two classes). Classifies a test point by which class has
/// the higher mean kernel similarity.
#[must_use]
pub fn kernel_ncc_accuracy<F: Fn(&[f64], &[f64]) -> f64>(
    train: &[(Vec<f64>, bool)],
    test: &[(Vec<f64>, bool)],
    k: F,
) -> f64 {
    let mut correct = 0usize;
    for (x, label) in test {
        let mut sum_a = 0.0;
        let mut na = 0usize;
        let mut sum_b = 0.0;
        let mut nb = 0usize;
        for (t, tl) in train {
            let s = k(x, t);
            if *tl {
                sum_a += s;
                na += 1;
            } else {
                sum_b += s;
                nb += 1;
            }
        }
        let mean_a = if na > 0 {
            sum_a / na as f64
        } else {
            f64::NEG_INFINITY
        };
        let mean_b = if nb > 0 {
            sum_b / nb as f64
        } else {
            f64::NEG_INFINITY
        };
        let pred = mean_a >= mean_b;
        if pred == *label {
            correct += 1;
        }
    }
    correct as f64 / test.len().max(1) as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kernel_is_symmetric_normalized_and_psd() {
        let data = vec![
            vec![0.1, 0.9],
            vec![0.8, 0.2],
            vec![0.5, 0.5],
            vec![0.2, 0.3],
        ];
        let mat = kernel_matrix(&data, |a, b| quantum_kernel(a, b, 2));
        let m = data.len();
        // Diagonal is 1 (|⟨φ|φ⟩|² = 1).
        for i in 0..m {
            assert!((mat[i * m + i] - 1.0).abs() < 1e-9);
        }
        let (sym, psd, min_eig) = validate_psd_symmetric(&mat, m, 1e-9);
        assert!(sym, "kernel must be symmetric");
        assert!(psd, "kernel must be PSD (min eig {min_eig})");
    }

    #[test]
    fn quantum_kernel_separates_a_simple_dataset() {
        // Two classes along opposite corners of the unit square.
        let train = vec![
            (vec![0.05, 0.05], true),
            (vec![0.1, 0.0], true),
            (vec![0.0, 0.1], true),
            (vec![0.95, 0.95], false),
            (vec![0.9, 1.0], false),
            (vec![1.0, 0.9], false),
        ];
        let test = vec![
            (vec![0.1, 0.1], true),
            (vec![0.9, 0.9], false),
            (vec![0.05, 0.15], true),
            (vec![0.95, 0.85], false),
        ];
        let acc_q = kernel_ncc_accuracy(&train, &test, |a, b| quantum_kernel(a, b, 2));
        let acc_rbf = kernel_ncc_accuracy(&train, &test, |a, b| rbf_kernel(a, b, 2.0));
        // The quantum kernel should classify this separable set well; we do NOT
        // claim it beats RBF — only that it is a valid, competitive kernel.
        assert!(acc_q >= 0.75, "quantum NCC accuracy {acc_q}");
        assert!(acc_rbf >= 0.75, "rbf NCC accuracy {acc_rbf}");
    }

    #[test]
    fn identical_points_have_unit_kernel() {
        let x = vec![0.3, 0.7];
        assert!((quantum_kernel(&x, &x, 2) - 1.0).abs() < 1e-9);
    }
}
