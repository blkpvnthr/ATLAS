//! Intermediate quantum-state extraction.
//!
//! These functions read genuine quantities from a simulated [`StateVector`]:
//! basis-state probabilities, complex amplitudes and relative phases, reduced
//! density matrices (partial trace), and von Neumann entanglement entropy.
//! Everything here is derived from the actual amplitudes — nothing fabricated.

use std::collections::BTreeMap;

use atlas_core::Complex64;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;

use crate::linalg::hermitian_eigenvalues;
use crate::statevector::StateVector;

/// Per-basis-state measurement probabilities `|amp_i|²`.
#[must_use]
pub fn probabilities(sv: &StateVector) -> Vec<f64> {
    sv.amps.iter().map(|a| a.norm_sqr()).collect()
}

/// Draws `shots` computational-basis measurement samples from the exact
/// distribution `|amp_i|²` of `sv`, using a seeded ChaCha20 RNG (the same `seed`
/// reproduces identical counts). Returns a map from basis index to observed
/// count. The sampled frequencies converge to [`probabilities`] as `shots → ∞`.
///
/// Reuses the exact amplitudes — nothing is fabricated; this is genuine
/// finite-shot Monte-Carlo measurement over the simulated statevector.
#[must_use]
pub fn sample_counts(sv: &StateVector, shots: u64, seed: u64) -> BTreeMap<usize, u64> {
    sample_counts_from_probabilities(&probabilities(sv), shots, seed)
}

/// Shot-samples a (nonnegative) weight distribution with a seeded ChaCha20 RNG,
/// returning `index → count`. The weights need not be exactly normalized; they
/// are sampled in proportion to their total. Deterministic for a fixed `seed`.
///
/// Uses inverse-CDF sampling (`O(log dim)` per shot) over the cumulative
/// distribution — genuine sampling from the actual probabilities.
#[must_use]
pub fn sample_counts_from_probabilities(
    probs: &[f64],
    shots: u64,
    seed: u64,
) -> BTreeMap<usize, u64> {
    let mut counts: BTreeMap<usize, u64> = BTreeMap::new();
    if probs.is_empty() || shots == 0 {
        return counts;
    }
    // Cumulative distribution for inverse-CDF sampling.
    let mut cdf = Vec::with_capacity(probs.len());
    let mut acc = 0.0;
    for &p in probs {
        acc += p.max(0.0);
        cdf.push(acc);
    }
    let total = acc;
    if total <= 0.0 {
        return counts;
    }
    let mut rng = ChaCha20Rng::seed_from_u64(seed);
    let last = cdf.len() - 1;
    for _ in 0..shots {
        let r = rng.gen::<f64>() * total;
        // First index whose cumulative mass is >= r (clamped for the r≈total edge).
        let idx = cdf.partition_point(|&v| v < r).min(last);
        *counts.entry(idx).or_insert(0) += 1;
    }
    counts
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Circuit, Gate};

    /// Builds the 3-qubit GHZ state (|000⟩ + |111⟩)/√2.
    fn ghz3() -> StateVector {
        let mut c = Circuit::new(3);
        c.push(Gate::H { q: 0 }).unwrap();
        c.push(Gate::Cx {
            control: 0,
            target: 1,
        })
        .unwrap();
        c.push(Gate::Cx {
            control: 1,
            target: 2,
        })
        .unwrap();
        StateVector::execute(&c).unwrap()
    }

    #[test]
    fn ghz_sampling_concentrates_on_all_zero_and_all_one() {
        let sv = ghz3();
        let shots = 50_000u64;
        let counts = sample_counts(&sv, shots, 12345);
        // Only |000⟩ (index 0) and |111⟩ (index 7) carry probability.
        assert!(counts.keys().all(|&i| i == 0 || i == 7), "counts {counts:?}");
        let c0 = *counts.get(&0).unwrap() as f64 / shots as f64;
        let c7 = *counts.get(&7).unwrap() as f64 / shots as f64;
        // Each should converge to 0.5 within sampling error.
        assert!((c0 - 0.5).abs() < 0.02, "P(000)≈{c0}");
        assert!((c7 - 0.5).abs() < 0.02, "P(111)≈{c7}");
    }

    #[test]
    fn same_seed_reproduces_identical_counts() {
        let sv = ghz3();
        let a = sample_counts(&sv, 10_000, 777);
        let b = sample_counts(&sv, 10_000, 777);
        assert_eq!(a, b, "identical seed must reproduce identical counts");
        let c = sample_counts(&sv, 10_000, 778);
        // A different seed should (with overwhelming probability) differ.
        assert_ne!(a, c, "different seeds should give different realizations");
    }

    #[test]
    fn sampled_frequencies_converge_to_analytic_probabilities() {
        // Non-trivial 2-qubit state with distinct amplitudes.
        let mut c = Circuit::new(2);
        c.push(Gate::Ry { q: 0, theta: 0.9 }).unwrap();
        c.push(Gate::Ry { q: 1, theta: 1.7 }).unwrap();
        let sv = StateVector::execute(&c).unwrap();
        let exact = probabilities(&sv);
        let shots = 200_000u64;
        let counts = sample_counts(&sv, shots, 2024);
        let mut tv = 0.0;
        for (i, &p) in exact.iter().enumerate() {
            let f = counts.get(&i).copied().unwrap_or(0) as f64 / shots as f64;
            tv += (f - p).abs();
        }
        tv *= 0.5;
        assert!(tv < 0.01, "total variation {tv} should be small");
    }

    #[test]
    fn zero_shots_yields_empty_counts() {
        let sv = ghz3();
        assert!(sample_counts(&sv, 0, 1).is_empty());
    }
}
