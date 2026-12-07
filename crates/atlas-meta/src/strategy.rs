//! M5.5 — Autonomous multi-objective meta-optimization.
//!
//! An execution strategy bundles a formulation, algorithm, backend, and
//! differentiation method with a predicted, normalized objective vector. The
//! optimizer applies **hard constraints first**, then ranks surviving candidates
//! by a weighted, risk-aware score, retains rejected candidates with reasons,
//! and exposes the Pareto front. Favorable scores never override hard
//! constraints (compatibility, resource, authorization).

use serde::{Deserialize, Serialize};

/// Normalized objectives, each in `[0,1]` where **lower is better**
/// (feasibility/reliability/accuracy are encoded as "shortfall" = 1 − quality).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Objectives {
    /// Latency (normalized).
    pub latency: f64,
    /// Memory (normalized).
    pub memory: f64,
    /// Execution cost (normalized).
    pub cost: f64,
    /// Solution error (normalized).
    pub error: f64,
    /// Infeasibility (0 = feasible).
    pub infeasibility: f64,
    /// Unreliability (0 = fully reliable).
    pub unreliability: f64,
    /// Accuracy shortfall (0 = exact).
    pub accuracy_shortfall: f64,
    /// Predictive uncertainty (0 = certain).
    pub uncertainty: f64,
}

impl Objectives {
    /// Zeroed objectives (ideal).
    #[must_use]
    pub fn ideal() -> Self {
        Self {
            latency: 0.0,
            memory: 0.0,
            cost: 0.0,
            error: 0.0,
            infeasibility: 0.0,
            unreliability: 0.0,
            accuracy_shortfall: 0.0,
            uncertainty: 0.0,
        }
    }

    fn as_array(&self) -> [f64; 8] {
        [
            self.latency,
            self.memory,
            self.cost,
            self.error,
            self.infeasibility,
            self.unreliability,
            self.accuracy_shortfall,
            self.uncertainty,
        ]
    }
}

/// Objective weights.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Weights {
    /// Per-objective weights (same order as [`Objectives::as_array`]).
    pub w: [f64; 8],
    /// Risk aversion: score penalty multiplier on `uncertainty`.
    pub risk_lambda: f64,
}

impl Default for Weights {
    fn default() -> Self {
        // Balanced default emphasizing correctness/feasibility over speed.
        Self {
            w: [1.0, 1.0, 0.5, 3.0, 5.0, 2.0, 2.0, 1.0],
            risk_lambda: 1.0,
        }
    }
}

/// Hard constraints applied before ranking.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HardConstraints {
    /// Maximum statevector memory (bytes).
    pub max_statevector_bytes: u64,
    /// Maximum acceptable predicted latency (ms); None = unlimited.
    pub max_latency_ms: Option<f64>,
    /// Require predicted feasibility.
    pub require_feasible: bool,
    /// QUANTUM_STRICT: forbid classical fallback strategies.
    pub quantum_strict: bool,
}

impl Default for HardConstraints {
    fn default() -> Self {
        Self {
            max_statevector_bytes: 256 * 1024 * 1024,
            max_latency_ms: None,
            require_feasible: true,
            quantum_strict: false,
        }
    }
}

/// A candidate execution strategy.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExecutionStrategy {
    /// Mathematical formulation label.
    pub formulation: String,
    /// Algorithm id.
    pub algorithm: String,
    /// Backend id.
    pub backend: String,
    /// Differentiation method (or `"none"`).
    pub diff_method: String,
    /// Whether this is a classical strategy.
    pub is_classical: bool,
    /// Predicted statevector bytes.
    pub statevector_bytes: u64,
    /// Predicted latency (ms).
    pub predicted_latency_ms: f64,
    /// Predicted objectives.
    pub objectives: Objectives,
}

impl ExecutionStrategy {
    /// Weighted, risk-aware score (lower is better).
    #[must_use]
    pub fn score(&self, weights: &Weights) -> f64 {
        let o = self.objectives.as_array();
        let mut s: f64 = o.iter().zip(weights.w.iter()).map(|(v, w)| v * w).sum();
        // Risk aversion adds an extra uncertainty penalty.
        s += weights.risk_lambda * self.objectives.uncertainty;
        s
    }

    /// Returns `Some(reason)` if this strategy violates a hard constraint.
    #[must_use]
    pub fn hard_violation(&self, c: &HardConstraints) -> Option<String> {
        if c.quantum_strict && self.is_classical {
            return Some("QUANTUM_STRICT forbids classical fallback".into());
        }
        if self.statevector_bytes > c.max_statevector_bytes {
            return Some(format!(
                "statevector {} B exceeds budget {} B",
                self.statevector_bytes, c.max_statevector_bytes
            ));
        }
        if let Some(maxl) = c.max_latency_ms {
            if self.predicted_latency_ms > maxl {
                return Some(format!(
                    "predicted latency {:.3} ms exceeds deadline {:.3} ms",
                    self.predicted_latency_ms, maxl
                ));
            }
        }
        if c.require_feasible && self.objectives.infeasibility > 1e-9 {
            return Some("predicted infeasible".into());
        }
        None
    }

    /// Pareto domination: `self` dominates `other` if it is no worse on every
    /// objective and strictly better on at least one.
    #[must_use]
    pub fn dominates(&self, other: &ExecutionStrategy) -> bool {
        let a = self.objectives.as_array();
        let b = other.objectives.as_array();
        let no_worse = a.iter().zip(b.iter()).all(|(x, y)| *x <= *y + 1e-12);
        let strictly_better = a.iter().zip(b.iter()).any(|(x, y)| *x < *y - 1e-12);
        no_worse && strictly_better
    }
}

/// A rejected candidate with its reason.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Rejection {
    /// The rejected strategy.
    pub strategy: ExecutionStrategy,
    /// Why it was rejected.
    pub reason: String,
}

/// Result of strategy optimization.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OptimizationOutcome {
    /// The selected strategy (None if all candidates were rejected).
    pub selected: Option<ExecutionStrategy>,
    /// Score of the selected strategy.
    pub selected_score: Option<f64>,
    /// Non-dominated (Pareto) strategies among the feasible set.
    pub pareto_front: Vec<ExecutionStrategy>,
    /// Rejected candidates with reasons (auditable).
    pub rejected: Vec<Rejection>,
    /// Human-readable rationale.
    pub rationale: String,
}

/// Computes the Pareto front of a set of strategies.
#[must_use]
pub fn pareto_front(candidates: &[ExecutionStrategy]) -> Vec<ExecutionStrategy> {
    candidates
        .iter()
        .filter(|c| !candidates.iter().any(|o| o.dominates(c)))
        .cloned()
        .collect()
}

/// Selects the best strategy: hard-constraint filter → weighted risk-aware score.
#[must_use]
pub fn optimize(
    candidates: &[ExecutionStrategy],
    weights: &Weights,
    constraints: &HardConstraints,
) -> OptimizationOutcome {
    let mut feasible = Vec::new();
    let mut rejected = Vec::new();
    for c in candidates {
        match c.hard_violation(constraints) {
            Some(reason) => rejected.push(Rejection {
                strategy: c.clone(),
                reason,
            }),
            None => feasible.push(c.clone()),
        }
    }
    let pareto = pareto_front(&feasible);
    let best = feasible
        .iter()
        .map(|s| (s.score(weights), s))
        .min_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    match best {
        Some((score, s)) => OptimizationOutcome {
            rationale: format!(
                "selected '{}'@'{}' with score {:.4} from {} feasible / {} rejected candidates",
                s.algorithm,
                s.backend,
                score,
                feasible.len(),
                rejected.len()
            ),
            selected: Some(s.clone()),
            selected_score: Some(score),
            pareto_front: pareto,
            rejected,
        },
        None => OptimizationOutcome {
            selected: None,
            selected_score: None,
            pareto_front: pareto,
            rationale: format!(
                "all {} candidates rejected by hard constraints",
                rejected.len()
            ),
            rejected,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn strat(
        algo: &str,
        backend: &str,
        latency: f64,
        error: f64,
        classical: bool,
    ) -> ExecutionStrategy {
        ExecutionStrategy {
            formulation: "f".into(),
            algorithm: algo.into(),
            backend: backend.into(),
            diff_method: "none".into(),
            is_classical: classical,
            statevector_bytes: 1024,
            predicted_latency_ms: latency,
            objectives: Objectives {
                latency,
                error,
                ..Objectives::ideal()
            },
        }
    }

    #[test]
    fn hard_constraints_filter_before_scoring() {
        // A fast but infeasible strategy must not be chosen over a feasible one.
        let mut infeasible = strat("grover", "rust.statevector", 0.1, 0.0, false);
        infeasible.objectives.infeasibility = 1.0;
        let feasible = strat("qaoa", "rust.statevector", 5.0, 0.0, false);
        let out = optimize(
            &[infeasible, feasible],
            &Weights::default(),
            &HardConstraints::default(),
        );
        assert_eq!(out.selected.unwrap().algorithm, "qaoa");
        assert_eq!(out.rejected.len(), 1);
    }

    #[test]
    fn quantum_strict_rejects_classical() {
        let classical = strat("brute_force", "cpu", 0.1, 0.0, true);
        let quantum = strat("qaoa", "rust.statevector", 5.0, 0.0, false);
        let c = HardConstraints {
            quantum_strict: true,
            ..Default::default()
        };
        let out = optimize(&[classical, quantum], &Weights::default(), &c);
        assert_eq!(out.selected.unwrap().algorithm, "qaoa");
        assert!(out
            .rejected
            .iter()
            .any(|r| r.reason.contains("QUANTUM_STRICT")));
    }

    #[test]
    fn lower_error_wins_at_equal_latency() {
        let hi = strat("a", "b1", 1.0, 0.5, false);
        let lo = strat("a", "b2", 1.0, 0.01, false);
        let out = optimize(&[hi, lo], &Weights::default(), &HardConstraints::default());
        assert_eq!(out.selected.unwrap().backend, "b2");
    }

    #[test]
    fn pareto_front_excludes_dominated() {
        let dominated = strat("a", "b1", 5.0, 0.5, false);
        let good = strat("a", "b2", 1.0, 0.01, false);
        let front = pareto_front(&[dominated, good.clone()]);
        assert_eq!(front.len(), 1);
        assert_eq!(front[0].backend, "b2");
    }

    #[test]
    fn all_rejected_yields_no_selection() {
        let mut s = strat("grover", "rust.statevector", 0.1, 0.0, false);
        s.statevector_bytes = u64::MAX;
        let out = optimize(&[s], &Weights::default(), &HardConstraints::default());
        assert!(out.selected.is_none());
    }
}
