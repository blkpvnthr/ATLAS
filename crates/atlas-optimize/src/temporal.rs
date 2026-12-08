//! Generic search-space optimization (§8/§9): observation windows, sampling
//! frequencies, lookbacks, horizons, representation dimensions, hyperparameters.
//!
//! The search space is declared (discrete / integer-range / real-range), and the
//! objective is a **declarative surrogate** supplied by the caller (no caller
//! code runs in ATLAS). We evaluate with bounded random search and grid search
//! and report the best configuration + trajectory. For temporal/predictive use,
//! the caller performs nested chronological validation on its side; ATLAS only
//! optimizes the declared surrogate.

use rand::Rng;
use rand_chacha::rand_core::SeedableRng;
use rand_chacha::ChaCha20Rng;
use serde::{Deserialize, Serialize};

/// A single search dimension.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SearchVariable {
    /// A discrete set of allowed values.
    Discrete {
        /// Variable name.
        name: String,
        /// Allowed values.
        choices: Vec<f64>,
    },
    /// An inclusive integer range with a step.
    IntRange {
        /// Variable name.
        name: String,
        /// Low bound (inclusive).
        lo: i64,
        /// High bound (inclusive).
        hi: i64,
        /// Step (≥1).
        step: i64,
    },
    /// A real range discretized into `steps` points.
    RealRange {
        /// Variable name.
        name: String,
        /// Low bound.
        lo: f64,
        /// High bound.
        hi: f64,
        /// Number of grid points (≥2).
        steps: usize,
    },
}

impl SearchVariable {
    /// Variable name.
    #[must_use]
    pub fn name(&self) -> &str {
        match self {
            SearchVariable::Discrete { name, .. }
            | SearchVariable::IntRange { name, .. }
            | SearchVariable::RealRange { name, .. } => name,
        }
    }

    /// The enumerated candidate values for this dimension.
    #[must_use]
    pub fn values(&self) -> Vec<f64> {
        match self {
            SearchVariable::Discrete { choices, .. } => choices.clone(),
            SearchVariable::IntRange { lo, hi, step, .. } => {
                let step = (*step).max(1);
                let mut v = Vec::new();
                let mut x = *lo;
                while x <= *hi {
                    v.push(x as f64);
                    x += step;
                }
                v
            }
            SearchVariable::RealRange { lo, hi, steps, .. } => {
                let steps = (*steps).max(2);
                (0..steps)
                    .map(|i| lo + (hi - lo) * (i as f64) / (steps as f64 - 1.0))
                    .collect()
            }
        }
    }
}

/// A declared search space.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchSpace {
    /// The dimensions.
    pub variables: Vec<SearchVariable>,
}

impl SearchSpace {
    /// Size of the full grid (product of per-dimension value counts).
    #[must_use]
    pub fn grid_size(&self) -> usize {
        self.variables
            .iter()
            .map(|v| v.values().len().max(1))
            .product()
    }

    /// Enumerate the full grid as configurations (capped at `max`).
    #[must_use]
    pub fn grid(&self, max: usize) -> Vec<Vec<f64>> {
        let mut configs = vec![vec![]];
        for var in &self.variables {
            let vals = var.values();
            let mut next = Vec::new();
            for c in &configs {
                for &v in &vals {
                    let mut nc = c.clone();
                    nc.push(v);
                    next.push(nc);
                    if next.len() >= max {
                        return next;
                    }
                }
            }
            configs = next;
        }
        configs
    }

    /// Sample one random configuration.
    fn sample(&self, rng: &mut ChaCha20Rng) -> Vec<f64> {
        self.variables
            .iter()
            .map(|var| {
                let vals = var.values();
                vals[rng.gen_range(0..vals.len().max(1)).min(vals.len() - 1)]
            })
            .collect()
    }
}

/// A declarative surrogate objective over a configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Surrogate {
    /// Separable unimodal peak: `score = −Σ weight_i (x_i − target_i)²`
    /// (maximize; known optimum at `target`). Models an ideal window/horizon.
    SeparablePeak {
        /// Per-dimension ideal values.
        target: Vec<f64>,
        /// Per-dimension weights.
        weight: Vec<f64>,
    },
}

impl Surrogate {
    /// Evaluate the surrogate at a configuration (higher is better).
    #[must_use]
    pub fn score(&self, config: &[f64]) -> f64 {
        match self {
            Surrogate::SeparablePeak { target, weight } => {
                let mut s = 0.0;
                for i in 0..config.len().min(target.len()) {
                    let w = weight.get(i).copied().unwrap_or(1.0);
                    s -= w * (config[i] - target[i]).powi(2);
                }
                s
            }
        }
    }
}

/// Search method.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SearchMethod {
    /// Exhaustive grid search (bounded).
    Grid,
    /// Random search with a fixed budget.
    Random,
}

/// Result of a search.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchResult {
    /// Best configuration (variable values, in declaration order).
    pub best_config: Vec<f64>,
    /// Best surrogate score.
    pub best_score: f64,
    /// Method used.
    pub method: String,
    /// Evaluations performed.
    pub evaluations: usize,
    /// Whether grid search covered the full space (proven optimum over the grid).
    pub exhaustive: bool,
    /// Best-so-far trajectory (score per checkpoint).
    pub trajectory: Vec<f64>,
}

/// Grid-size cap (keeps bounded).
const GRID_CAP: usize = 100_000;

/// Run a search over `space` optimizing `surrogate` (maximization).
#[must_use]
pub fn run_search(
    space: &SearchSpace,
    surrogate: &Surrogate,
    method: SearchMethod,
    budget_evals: usize,
    seed: u64,
) -> SearchResult {
    let mut best_config = vec![];
    let mut best_score = f64::NEG_INFINITY;
    let mut trajectory = Vec::new();
    let mut evals = 0usize;

    let full_grid = space.grid_size();
    let exhaustive = matches!(method, SearchMethod::Grid) && full_grid <= GRID_CAP;

    match method {
        SearchMethod::Grid => {
            for config in space.grid(GRID_CAP) {
                let s = surrogate.score(&config);
                evals += 1;
                if s > best_score {
                    best_score = s;
                    best_config = config;
                }
                if evals % 16 == 0 {
                    trajectory.push(best_score);
                }
            }
        }
        SearchMethod::Random => {
            let mut rng = ChaCha20Rng::seed_from_u64(seed);
            let budget = budget_evals.clamp(1, GRID_CAP);
            for i in 0..budget {
                let config = space.sample(&mut rng);
                let s = surrogate.score(&config);
                evals += 1;
                if s > best_score {
                    best_score = s;
                    best_config = config;
                }
                if i % 16 == 0 {
                    trajectory.push(best_score);
                }
            }
        }
    }
    trajectory.push(best_score);

    SearchResult {
        best_config,
        best_score,
        method: match method {
            SearchMethod::Grid => "grid".into(),
            SearchMethod::Random => "random".into(),
        },
        evaluations: evals,
        exhaustive,
        trajectory,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn space() -> SearchSpace {
        SearchSpace {
            variables: vec![
                SearchVariable::IntRange {
                    name: "window".into(),
                    lo: 2,
                    hi: 20,
                    step: 1,
                },
                SearchVariable::IntRange {
                    name: "horizon".into(),
                    lo: 1,
                    hi: 10,
                    step: 1,
                },
            ],
        }
    }

    #[test]
    fn grid_finds_the_known_peak() {
        let surr = Surrogate::SeparablePeak {
            target: vec![7.0, 3.0],
            weight: vec![1.0, 1.0],
        };
        let r = run_search(&space(), &surr, SearchMethod::Grid, 0, 0);
        assert!(r.exhaustive);
        assert_eq!(r.best_config, vec![7.0, 3.0]);
        assert!(
            (r.best_score - 0.0).abs() < 1e-9,
            "peak score 0, got {}",
            r.best_score
        );
    }

    #[test]
    fn random_search_is_deterministic_and_near_optimal() {
        let surr = Surrogate::SeparablePeak {
            target: vec![7.0, 3.0],
            weight: vec![1.0, 1.0],
        };
        let a = run_search(&space(), &surr, SearchMethod::Random, 500, 42);
        let b = run_search(&space(), &surr, SearchMethod::Random, 500, 42);
        assert_eq!(a.best_config, b.best_config, "deterministic given seed");
        // Full grid is only 190 configs; 500 random draws almost surely hit the peak.
        assert_eq!(a.best_config, vec![7.0, 3.0]);
    }

    #[test]
    fn grid_size_and_enumeration_are_bounded() {
        assert_eq!(space().grid_size(), 19 * 10);
        assert_eq!(space().grid(1000).len(), 190);
        assert_eq!(space().grid(5).len(), 5);
    }
}
