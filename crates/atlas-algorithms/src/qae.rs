//! Quantum Amplitude Estimation (M4.6) — maximum-likelihood (MLAE).
//!
//! Estimates `a = |⟨good|A|0⟩|²` where `A = H^⊗n` prepares a uniform
//! superposition and the "good" subspace is a set of marked basis states
//! (so the true `a = M/N`). Grover powers `m_k` amplify the good probability to
//! `p_k = sin²((2m_k+1)θ)`, `a = sin²θ`. Measurements are sampled (seeded) per
//! power and the amplitude recovered by maximizing the binomial likelihood over
//! `θ`. Compared against classical Monte Carlo on the same preparation.
//!
//! Honesty: this is exact-simulation + sampled measurement; no physical speedup
//! is claimed. Oracle-query cost is reported alongside the classical shot count.

use std::f64::consts::FRAC_PI_2;

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;

use crate::grover::grover_search;

/// Result of amplitude estimation.
#[derive(Debug, Clone)]
pub struct AmplitudeEstimate {
    /// Estimated amplitude `a`.
    pub a_estimate: f64,
    /// True amplitude (known for this uniform-preparation setting).
    pub a_true: f64,
    /// Classical Monte Carlo estimate (same total shots, no amplification).
    pub a_monte_carlo: f64,
    /// Half-width of the θ grid cell (a coarse uncertainty proxy).
    pub theta_resolution: f64,
    /// Total Grover oracle queries across all powers.
    pub oracle_queries: usize,
    /// Total measurement shots.
    pub shots_total: usize,
}

/// Samples a binomial(count, p) via `rng`.
fn sample_binomial(count: usize, p: f64, rng: &mut ChaCha20Rng) -> usize {
    (0..count).filter(|_| rng.gen::<f64>() < p).count()
}

/// Runs MLAE for the uniform preparation with the given marked set.
///
/// `powers` are the Grover powers `m_k`; `shots` measurements per power.
#[must_use]
pub fn estimate_amplitude(
    n: usize,
    marked: &[usize],
    powers: &[usize],
    shots: usize,
    seed: u64,
) -> AmplitudeEstimate {
    let dim = 1usize << n;
    let a_true = marked.len() as f64 / dim as f64;
    let mut rng = ChaCha20Rng::seed_from_u64(seed);

    // Collect sampled good-counts at each power from exact Grover probabilities.
    let mut observations: Vec<(usize, usize)> = Vec::new(); // (m_k, good_count)
    let mut oracle_queries = 0usize;
    for &m in powers {
        let res = grover_search(n, marked, m);
        oracle_queries += res.oracle_queries;
        let good = sample_binomial(shots, res.success_probability.clamp(0.0, 1.0), &mut rng);
        observations.push((m, good));
    }

    // Maximum-likelihood over θ (grid). p_k(θ) = sin²((2m+1)θ), a = sin²θ.
    let grid = 20_000usize;
    let mut best_theta = 0.0;
    let mut best_ll = f64::NEG_INFINITY;
    for g in 0..=grid {
        let theta = FRAC_PI_2 * g as f64 / grid as f64;
        let mut ll = 0.0;
        for &(m, h) in &observations {
            // Likelihood model p_k(θ) = sin²((2m+1)θ).
            let pk = ((2 * m + 1) as f64 * theta)
                .sin()
                .powi(2)
                .clamp(1e-12, 1.0 - 1e-12);
            ll += h as f64 * pk.ln() + (shots - h) as f64 * (1.0 - pk).ln();
        }
        if ll > best_ll {
            best_ll = ll;
            best_theta = theta;
        }
    }
    let a_estimate = best_theta.sin().powi(2);

    // Classical Monte Carlo: sample the preparation (power 0) with the same
    // total number of shots.
    let total_shots = shots * powers.len().max(1);
    let good_mc = sample_binomial(total_shots, a_true, &mut rng);
    let a_monte_carlo = good_mc as f64 / total_shots as f64;

    AmplitudeEstimate {
        a_estimate,
        a_true,
        a_monte_carlo,
        theta_resolution: FRAC_PI_2 / grid as f64,
        oracle_queries,
        shots_total: total_shots,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recovers_known_amplitude() {
        // n=3, 2 marked → a = 2/8 = 0.25.
        let n = 3;
        let marked = vec![1, 6];
        let powers = vec![0, 1, 2, 3, 4, 5, 6];
        let est = estimate_amplitude(n, &marked, &powers, 200, 12345);
        assert!((est.a_true - 0.25).abs() < 1e-12);
        // MLAE should recover a within a few percent.
        assert!(
            (est.a_estimate - est.a_true).abs() < 0.03,
            "a_est={} a_true={}",
            est.a_estimate,
            est.a_true
        );
        assert!(est.oracle_queries > 0);
    }

    #[test]
    fn single_marked_amplitude() {
        // n=4, 1 marked → a = 1/16 = 0.0625.
        let n = 4;
        let est = estimate_amplitude(n, &[9], &[0, 1, 2, 3, 4, 5, 6, 7], 400, 999);
        assert!((est.a_true - 0.0625).abs() < 1e-12);
        assert!(
            (est.a_estimate - est.a_true).abs() < 0.03,
            "a_est={} a_true={}",
            est.a_estimate,
            est.a_true
        );
    }
}
