//! Independent classical reference solvers for QUBO/Ising models.
//!
//! These exist to **falsify** quantum results: every quantum solution is
//! compared against an independent classical ground truth. [`BruteForce`] is
//! exact (enumerates all `2^n` states) and is the gold standard for small
//! instances; [`SimulatedAnnealing`] is a seeded heuristic for larger ones.

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;

use atlas_core::{AtlasError, Result};

use crate::qubo::Qubo;

/// A classical solution: the minimizing assignment and its energy.
#[derive(Debug, Clone, PartialEq)]
pub struct Solution {
    /// Binary assignment over the QUBO's variables.
    pub assignment: Vec<bool>,
    /// QUBO energy of `assignment`.
    pub energy: f64,
}

/// Common interface for classical QUBO solvers.
pub trait ClassicalSolver {
    /// Returns the best assignment found for `qubo`.
    ///
    /// # Errors
    /// Implementation-specific (e.g. problem too large for exact enumeration).
    fn solve(&self, qubo: &Qubo) -> Result<Solution>;
}

/// Exact solver by exhaustive enumeration of all `2^n` assignments.
#[derive(Debug, Clone)]
pub struct BruteForce {
    /// Maximum `n` permitted (guards against accidental exponential blowup).
    pub max_vars: usize,
}

impl Default for BruteForce {
    fn default() -> Self {
        Self { max_vars: 24 }
    }
}

impl ClassicalSolver for BruteForce {
    fn solve(&self, qubo: &Qubo) -> Result<Solution> {
        if qubo.n > self.max_vars {
            return Err(AtlasError::InvalidArgument(format!(
                "brute force refused: n={} exceeds max_vars={}",
                qubo.n, self.max_vars
            )));
        }
        let dim = 1usize << qubo.n;
        let mut best_x = vec![false; qubo.n];
        let mut best_e = f64::INFINITY;
        let mut x = vec![false; qubo.n];
        for index in 0..dim {
            for (i, xi) in x.iter_mut().enumerate() {
                *xi = (index >> i) & 1 == 1;
            }
            let e = qubo.energy(&x);
            if e < best_e {
                best_e = e;
                best_x.copy_from_slice(&x);
            }
        }
        Ok(Solution {
            assignment: best_x,
            energy: best_e,
        })
    }
}

/// Seeded simulated-annealing heuristic. Deterministic given `seed`.
#[derive(Debug, Clone)]
pub struct SimulatedAnnealing {
    /// RNG seed (fixes the whole trajectory → reproducible).
    pub seed: u64,
    /// Number of sweeps (each sweep attempts `n` single-bit flips).
    pub sweeps: usize,
    /// Number of random restarts; the best over restarts is returned.
    pub restarts: usize,
    /// Initial temperature.
    pub t_start: f64,
    /// Final temperature.
    pub t_end: f64,
}

impl Default for SimulatedAnnealing {
    fn default() -> Self {
        Self {
            seed: 0xA7_1A5,
            sweeps: 2000,
            restarts: 8,
            t_start: 5.0,
            t_end: 0.01,
        }
    }
}

impl SimulatedAnnealing {
    fn run_once(&self, qubo: &Qubo, rng: &mut ChaCha20Rng) -> Solution {
        let n = qubo.n;
        let mut x: Vec<bool> = (0..n).map(|_| rng.gen::<bool>()).collect();
        let mut e = qubo.energy(&x);
        let mut best_x = x.clone();
        let mut best_e = e;

        let sweeps = self.sweeps.max(1);
        for sweep in 0..sweeps {
            // Geometric cooling schedule.
            let frac = sweep as f64 / sweeps as f64;
            let t = self.t_start * (self.t_end / self.t_start).powf(frac);
            for _ in 0..n.max(1) {
                let bit = rng.gen_range(0..n.max(1));
                // Flip, evaluate delta.
                x[bit] = !x[bit];
                let e_new = qubo.energy(&x);
                let delta = e_new - e;
                let accept = delta <= 0.0 || rng.gen::<f64>() < (-delta / t.max(1e-12)).exp();
                if accept {
                    e = e_new;
                    if e < best_e {
                        best_e = e;
                        best_x.copy_from_slice(&x);
                    }
                } else {
                    x[bit] = !x[bit]; // revert
                }
            }
        }
        Solution {
            assignment: best_x,
            energy: best_e,
        }
    }
}

impl ClassicalSolver for SimulatedAnnealing {
    fn solve(&self, qubo: &Qubo) -> Result<Solution> {
        if qubo.n == 0 {
            return Ok(Solution {
                assignment: vec![],
                energy: qubo.offset,
            });
        }
        let mut rng = ChaCha20Rng::seed_from_u64(self.seed);
        let mut best: Option<Solution> = None;
        for _ in 0..self.restarts.max(1) {
            let sol = self.run_once(qubo, &mut rng);
            if best.as_ref().map(|b| sol.energy < b.energy).unwrap_or(true) {
                best = Some(sol);
            }
        }
        Ok(best.expect("at least one restart"))
    }
}
