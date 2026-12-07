//! Dürr–Høyer quantum minimum finding (M4.5).
//!
//! Finds `argmin_i f(i)` by repeated Grover search with a *threshold oracle*:
//! states with `f(i) < f(y)` for the current incumbent `y` are marked, a
//! Grover round amplifies them, a measurement proposes a new candidate, and the
//! incumbent is updated when improved. Randomized (seeded `ChaCha20`), with
//! iteration/query budgets. Validated against classical minimum finding.
//!
//! Honesty: query cost is accounted for; no speedup is claimed beyond the
//! measured oracle-query count vs the classical scan.

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;

use crate::grover::grover_search;

/// Result of minimum finding.
#[derive(Debug, Clone)]
pub struct MinFindResult {
    /// Index found.
    pub argmin: usize,
    /// Value at `argmin`.
    pub value: f64,
    /// Total Grover oracle queries used.
    pub oracle_queries: usize,
    /// Whether it matched the true classical minimum.
    pub matched_classical: bool,
}

/// Samples a basis-state index from a probability distribution using `rng`.
fn sample_index(probs: &[f64], rng: &mut ChaCha20Rng) -> usize {
    let r: f64 = rng.gen::<f64>();
    let mut acc = 0.0;
    for (i, &p) in probs.iter().enumerate() {
        acc += p;
        if r <= acc {
            return i;
        }
    }
    probs.len() - 1
}

/// Runs Dürr–Høyer minimum finding over `f` on `2^n` indices.
///
/// `max_rounds` bounds the outer loop; `seed` fixes the trajectory.
#[must_use]
pub fn minimum_find<F: Fn(usize) -> f64>(
    n: usize,
    f: &F,
    max_rounds: usize,
    seed: u64,
) -> MinFindResult {
    let dim = 1usize << n;
    let mut rng = ChaCha20Rng::seed_from_u64(seed);
    let sqrt_n = (dim as f64).sqrt();
    let lambda = 8.0 / 7.0;

    // Random initial incumbent.
    let mut y = rng.gen_range(0..dim);
    let mut fy = f(y);
    let mut m = 1.0f64;
    let mut oracle_queries = 0usize;

    for _ in 0..max_rounds {
        let marked: Vec<usize> = (0..dim).filter(|&i| f(i) < fy).collect();
        if marked.is_empty() {
            break; // incumbent is the minimum over all indices
        }
        let j = rng.gen_range(0..(m.ceil() as usize).max(1));
        let res = grover_search(n, &marked, j);
        oracle_queries += res.oracle_queries;
        let candidate = sample_index(&res.probabilities, &mut rng);
        let fc = f(candidate);
        if fc < fy {
            y = candidate;
            fy = fc;
            m = 1.0;
        } else {
            m = (lambda * m).min(sqrt_n);
        }
    }

    // Classical reference.
    let (true_arg, true_val) = (0..dim)
        .map(|i| (i, f(i)))
        .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
        .unwrap();

    MinFindResult {
        argmin: y,
        value: fy,
        oracle_queries,
        matched_classical: (fy - true_val).abs() < 1e-12 || y == true_arg,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_minimum_of_small_function() {
        // f(i) = (i - 5)^2 over N=8; min at i=5.
        let n = 3;
        let f = |i: usize| ((i as f64) - 5.0).powi(2);
        // Across several seeds, Dürr–Høyer should reliably find the true min.
        let mut successes = 0;
        for seed in 0..12u64 {
            let res = minimum_find(n, &f, 20, seed);
            if res.argmin == 5 {
                successes += 1;
            }
        }
        assert!(successes >= 11, "found true min in {successes}/12 runs");
    }

    #[test]
    fn matched_classical_flag_is_set() {
        let n = 4;
        let f = |i: usize| {
            // A non-trivial landscape with a unique minimum at i=9.
            let x = i as f64;
            (x - 9.0).powi(2) + 0.1 * (x).sin()
        };
        let res = minimum_find(n, &f, 40, 7);
        assert!(
            res.matched_classical,
            "argmin={} value={}",
            res.argmin, res.value
        );
        assert!(res.oracle_queries > 0);
    }
}
