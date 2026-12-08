//! General continuous optimization (§6) with independently validated reference
//! problems. Declarative forms only (no caller code): registered benchmarks with
//! known optima (sphere, Rosenbrock) and a caller-declared convex quadratic
//! `xᵀQx + bᵀx`. Solved with multi-restart Nelder–Mead (reused from
//! `atlas-algorithms`); the optimality gap is reported against the known optimum
//! where one exists.

use atlas_algorithms::optimizer::nelder_mead;
use serde::{Deserialize, Serialize};

/// A declarative continuous objective.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "form", rename_all = "snake_case")]
pub enum ContinuousForm {
    /// `min Σ xᵢ²` — optimum 0 at the origin (positive control).
    Sphere {
        /// Dimension.
        dim: usize,
    },
    /// Rosenbrock — optimum 0 at `(1,…,1)` (hard, non-convex positive control).
    Rosenbrock {
        /// Dimension (≥2).
        dim: usize,
    },
    /// Caller-declared convex quadratic `min xᵀQx + bᵀx` (Q should be PSD).
    Quadratic {
        /// Symmetric PSD matrix (n×n).
        q: Vec<Vec<f64>>,
        /// Linear term (length n).
        b: Vec<f64>,
    },
}

impl ContinuousForm {
    fn dim(&self) -> usize {
        match self {
            ContinuousForm::Sphere { dim } | ContinuousForm::Rosenbrock { dim } => *dim,
            ContinuousForm::Quadratic { b, .. } => b.len(),
        }
    }

    fn eval(&self, x: &[f64]) -> f64 {
        match self {
            ContinuousForm::Sphere { .. } => x.iter().map(|v| v * v).sum(),
            ContinuousForm::Rosenbrock { .. } => (0..x.len().saturating_sub(1))
                .map(|i| 100.0 * (x[i + 1] - x[i] * x[i]).powi(2) + (1.0 - x[i]).powi(2))
                .sum(),
            ContinuousForm::Quadratic { q, b } => {
                let n = x.len();
                let mut v = 0.0;
                for i in 0..n {
                    v += b[i] * x[i];
                    for j in 0..n {
                        v += x[i] * q[i][j] * x[j];
                    }
                }
                v
            }
        }
    }

    /// Known global optimum value, if one is defined for this form.
    fn known_optimum(&self) -> Option<f64> {
        match self {
            ContinuousForm::Sphere { .. } | ContinuousForm::Rosenbrock { .. } => Some(0.0),
            ContinuousForm::Quadratic { .. } => None,
        }
    }
}

/// Result of a continuous solve.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContinuousResult {
    /// Best point.
    pub x: Vec<f64>,
    /// Objective value.
    pub value: f64,
    /// Optimality gap vs the known optimum (absolute), if available.
    pub optimality_gap: Option<f64>,
    /// Total objective evaluations.
    pub evaluations: usize,
    /// Best-so-far trajectory (per restart).
    pub trajectory: Vec<f64>,
}

/// Minimizes a continuous form with multi-restart Nelder–Mead.
#[must_use]
pub fn solve_continuous(form: &ContinuousForm, seed: u64) -> ContinuousResult {
    let n = form.dim().max(1);
    let restarts = 8usize;
    let mut best_x = vec![0.0; n];
    let mut best = f64::INFINITY;
    let mut evals = 0usize;
    let mut trajectory = Vec::new();

    // Deterministic, seed-varied start points (a simple LCG — no RNG dep).
    let mut s = seed
        .wrapping_mul(2862933555777941757)
        .wrapping_add(3037000493);
    for _ in 0..restarts {
        let x0: Vec<f64> = (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (((s >> 33) as f64) / (u32::MAX as f64)) * 4.0 - 2.0 // in [-2, 2]
            })
            .collect();
        let r = nelder_mead(|x| form.eval(x), &x0, 0.5, 2000, 1e-10);
        evals += r.evaluations;
        if r.value < best {
            best = r.value;
            best_x = r.x;
        }
        trajectory.push(best);
    }

    ContinuousResult {
        optimality_gap: form.known_optimum().map(|opt| (best - opt).abs()),
        x: best_x,
        value: best,
        evaluations: evals,
        trajectory,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sphere_reaches_global_optimum() {
        let r = solve_continuous(&ContinuousForm::Sphere { dim: 4 }, 7);
        assert!(r.value < 1e-6, "sphere min ≈ 0, got {}", r.value);
        assert!(r.optimality_gap.unwrap() < 1e-6);
        for xi in &r.x {
            assert!(xi.abs() < 1e-2, "origin, got {xi}");
        }
    }

    #[test]
    fn rosenbrock_converges_near_the_valley_minimum() {
        let r = solve_continuous(&ContinuousForm::Rosenbrock { dim: 2 }, 11);
        // Non-convex; multi-restart Nelder–Mead gets close to (1,1), value ≈ 0.
        assert!(r.value < 1e-3, "rosenbrock value {}", r.value);
        assert!(
            (r.x[0] - 1.0).abs() < 0.1 && (r.x[1] - 1.0).abs() < 0.1,
            "x={:?}",
            r.x
        );
    }

    #[test]
    fn quadratic_minimizes_to_analytic_optimum() {
        // min x0^2 + x1^2 - 2 x0 - 4 x1  →  optimum at (1, 2), value -5.
        let form = ContinuousForm::Quadratic {
            q: vec![vec![1.0, 0.0], vec![0.0, 1.0]],
            b: vec![-2.0, -4.0],
        };
        let r = solve_continuous(&form, 3);
        assert!((r.value - (-5.0)).abs() < 1e-5, "value {}", r.value);
        assert!(
            (r.x[0] - 1.0).abs() < 1e-2 && (r.x[1] - 2.0).abs() < 1e-2,
            "x={:?}",
            r.x
        );
    }
}
