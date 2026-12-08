//! Constrained multi-objective optimization (§6): Pareto-front construction over
//! a bounded binary decision space with hard feasibility constraints, objective
//! normalization, and explicit per-objective spread (uncertainty). Declarative
//! linear objectives only; small spaces are enumerated exactly so the reported
//! front is the true non-dominated set (no heuristic approximation).

use serde::{Deserialize, Serialize};

/// Objective sense.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Sense {
    /// Higher is better.
    Maximize,
    /// Lower is better.
    Minimize,
}

/// A declarative linear objective over binary variables.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LinearObjective {
    /// Name.
    pub name: String,
    /// Per-variable coefficients (length n).
    pub coeffs: Vec<f64>,
    /// Sense.
    pub sense: Sense,
}

/// A multi-objective problem.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MultiObjectiveSpec {
    /// Number of binary variables.
    pub n_vars: usize,
    /// Objectives (≥2).
    pub objectives: Vec<LinearObjective>,
    /// Optional exact cardinality (number of selected variables).
    #[serde(default)]
    pub cardinality: Option<usize>,
    /// Optional at-most cardinality.
    #[serde(default)]
    pub max_select: Option<usize>,
}

/// A Pareto-optimal point.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParetoPoint {
    /// Binary assignment.
    pub assignment: Vec<bool>,
    /// Raw per-objective values (in each objective's own units).
    pub objectives: Vec<f64>,
    /// Per-objective values normalized to [0,1] (1 = best over the feasible set).
    pub normalized: Vec<f64>,
}

/// Result of a multi-objective solve.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MultiObjectiveResult {
    /// The exact Pareto (non-dominated) front.
    pub front: Vec<ParetoPoint>,
    /// Number of feasible points evaluated.
    pub feasible_count: usize,
    /// Per-objective spread (max−min over the feasible set) — a scale/uncertainty cue.
    pub objective_spread: Vec<f64>,
    /// Whether any feasible point exists.
    pub feasible: bool,
}

fn feasible(assign: &[bool], spec: &MultiObjectiveSpec) -> bool {
    let k = assign.iter().filter(|&&b| b).count();
    if let Some(c) = spec.cardinality {
        if k != c {
            return false;
        }
    }
    if let Some(m) = spec.max_select {
        if k > m {
            return false;
        }
    }
    true
}

fn value(obj: &LinearObjective, assign: &[bool]) -> f64 {
    let raw: f64 = assign
        .iter()
        .enumerate()
        .filter(|&(_, &b)| b)
        .map(|(i, _)| obj.coeffs.get(i).copied().unwrap_or(0.0))
        .sum();
    // Normalize sense: everything is treated as "higher is better" internally.
    match obj.sense {
        Sense::Maximize => raw,
        Sense::Minimize => -raw,
    }
}

/// Dominance: `a` dominates `b` iff a ≥ b in every objective (higher-is-better,
/// internal sense) and strictly greater in at least one.
fn dominates(a: &[f64], b: &[f64]) -> bool {
    let mut strictly = false;
    for (x, y) in a.iter().zip(b.iter()) {
        if *x < *y - 1e-12 {
            return false;
        }
        if *x > *y + 1e-12 {
            strictly = true;
        }
    }
    strictly
}

/// Constructs the exact Pareto front (binary enumeration; `n_vars` must be ≤ 20).
#[must_use]
pub fn solve(spec: &MultiObjectiveSpec) -> MultiObjectiveResult {
    let n = spec.n_vars.min(20);
    let m = spec.objectives.len();
    let dim = 1usize << n;

    let mut feas: Vec<(Vec<bool>, Vec<f64>)> = Vec::new();
    for idx in 0..dim {
        let assign: Vec<bool> = (0..n).map(|i| (idx >> i) & 1 == 1).collect();
        if !feasible(&assign, spec) {
            continue;
        }
        let internal: Vec<f64> = spec.objectives.iter().map(|o| value(o, &assign)).collect();
        feas.push((assign, internal));
    }

    if feas.is_empty() {
        return MultiObjectiveResult {
            front: vec![],
            feasible_count: 0,
            objective_spread: vec![0.0; m],
            feasible: false,
        };
    }

    // Per-objective min/max (internal sense) for normalization + spread.
    let mut lo = vec![f64::INFINITY; m];
    let mut hi = vec![f64::NEG_INFINITY; m];
    for (_, v) in &feas {
        for k in 0..m {
            lo[k] = lo[k].min(v[k]);
            hi[k] = hi[k].max(v[k]);
        }
    }

    // Non-dominated set.
    let mut front = Vec::new();
    for (i, (assign, vi)) in feas.iter().enumerate() {
        let dominated = feas
            .iter()
            .enumerate()
            .any(|(j, (_, vj))| j != i && dominates(vj, vi));
        if dominated {
            continue;
        }
        let normalized: Vec<f64> = (0..m)
            .map(|k| {
                let span = hi[k] - lo[k];
                if span.abs() < 1e-12 {
                    1.0
                } else {
                    (vi[k] - lo[k]) / span
                }
            })
            .collect();
        // Report objectives back in each objective's own (external) sense.
        let external: Vec<f64> = spec
            .objectives
            .iter()
            .zip(vi.iter())
            .map(|(o, &x)| match o.sense {
                Sense::Maximize => x,
                Sense::Minimize => -x,
            })
            .collect();
        front.push(ParetoPoint {
            assignment: assign.clone(),
            objectives: external,
            normalized,
        });
    }

    MultiObjectiveResult {
        objective_spread: (0..m).map(|k| hi[k] - lo[k]).collect(),
        feasible_count: feas.len(),
        feasible: true,
        front,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn obj(name: &str, coeffs: &[f64], sense: Sense) -> LinearObjective {
        LinearObjective {
            name: name.into(),
            coeffs: coeffs.to_vec(),
            sense,
        }
    }

    #[test]
    fn two_objective_tradeoff_front_is_exact() {
        // Maximize value and (minimize cost == maximize -cost). Variable 0 is
        // high value + high cost; variable 1 is low value + low cost → both the
        // {0} and {1} selections are non-dominated, {} and {0,1} may be too.
        let spec = MultiObjectiveSpec {
            n_vars: 2,
            objectives: vec![
                obj("value", &[3.0, 1.0], Sense::Maximize),
                obj("cost", &[3.0, 1.0], Sense::Minimize),
            ],
            cardinality: None,
            max_select: None,
        };
        let r = solve(&spec);
        assert!(r.feasible);
        // No point on the front dominates another.
        for a in &r.front {
            for b in &r.front {
                if a.assignment != b.assignment {
                    let an: Vec<f64> = a.normalized.clone();
                    let bn: Vec<f64> = b.normalized.clone();
                    assert!(!super::dominates(&an, &bn), "front must be non-dominated");
                }
            }
        }
        // The empty set (value 0, cost 0) and the full set are both extreme,
        // non-dominated trade-offs → front has ≥ 2 points.
        assert!(
            r.front.len() >= 2,
            "expected a trade-off front, got {}",
            r.front.len()
        );
    }

    #[test]
    fn cardinality_constrains_the_front() {
        let spec = MultiObjectiveSpec {
            n_vars: 4,
            objectives: vec![
                obj("a", &[4.0, 3.0, 2.0, 1.0], Sense::Maximize),
                obj("b", &[1.0, 2.0, 3.0, 4.0], Sense::Maximize),
            ],
            cardinality: Some(2),
            max_select: None,
        };
        let r = solve(&spec);
        assert!(r.feasible);
        for p in &r.front {
            assert_eq!(p.assignment.iter().filter(|&&b| b).count(), 2);
        }
        // C(4,2)=6 feasible points.
        assert_eq!(r.feasible_count, 6);
    }
}
