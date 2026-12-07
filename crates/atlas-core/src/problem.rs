//! The unified mathematical optimization-problem contract.
//!
//! This is the single entry contract every ATLAS workload speaks. A workload
//! constructs an [`OptimizationProblem`] over binary decision variables with a
//! quadratic objective and linear constraints. Downstream, `atlas-opt` encodes
//! it into a QUBO/Ising model and `atlas-algorithms` solves it. Keeping the
//! contract minimal and explicit makes feasibility verification unambiguous.

use crate::error::{AtlasError, Result};
use serde::{Deserialize, Serialize};

/// Optimization direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Sense {
    /// Minimize the objective.
    Minimize,
    /// Maximize the objective.
    Maximize,
}

/// Relational operator for a linear constraint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Relation {
    /// Less-than-or-equal (`≤`).
    Le,
    /// Equal (`=`).
    Eq,
    /// Greater-than-or-equal (`≥`).
    Ge,
}

/// A linear constraint `Σ coeffs[i]·x[i]  <rel>  rhs` over binary variables.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LinearConstraint {
    /// Coefficient per decision variable (length must equal `num_vars`).
    pub coeffs: Vec<f64>,
    /// The relation.
    pub relation: Relation,
    /// Right-hand side.
    pub rhs: f64,
    /// Human-readable label used in feasibility reports and events.
    pub label: String,
}

impl LinearConstraint {
    /// Evaluates the left-hand side `Σ coeffs[i]·x[i]` for a binary assignment.
    #[must_use]
    pub fn lhs(&self, x: &[bool]) -> f64 {
        self.coeffs
            .iter()
            .zip(x.iter())
            .filter(|(_, &xi)| xi)
            .map(|(c, _)| *c)
            .sum()
    }

    /// Returns the signed violation amount (0.0 if satisfied). For `Le`, the
    /// positive overshoot; for `Ge`, the positive shortfall; for `Eq`, the
    /// absolute deviation.
    #[must_use]
    pub fn violation(&self, x: &[bool]) -> f64 {
        let lhs = self.lhs(x);
        match self.relation {
            Relation::Le => (lhs - self.rhs).max(0.0),
            Relation::Ge => (self.rhs - lhs).max(0.0),
            Relation::Eq => (lhs - self.rhs).abs(),
        }
    }
}

/// A quadratic objective over binary variables:
/// `Σ linear[i]·x[i] + Σ quadratic[(i,j)]·x[i]·x[j] + constant`.
///
/// Quadratic terms are stored with `i <= j`. A term with `i == j` is a square
/// `x_i^2`; since `x_i ∈ {0,1}` implies `x_i^2 = x_i`, encoders fold such terms
/// into the linear part, but the contract permits them for expressiveness.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Objective {
    /// Linear coefficients (length `num_vars`).
    pub linear: Vec<f64>,
    /// Quadratic terms keyed by an ordered index pair `(i, j)` with `i <= j`.
    pub quadratic: Vec<((usize, usize), f64)>,
    /// Constant offset.
    pub constant: f64,
    /// Optimization sense.
    pub sense: Sense,
}

impl Objective {
    /// Evaluates the objective for a binary assignment.
    #[must_use]
    pub fn evaluate(&self, x: &[bool]) -> f64 {
        let mut v = self.constant;
        for (i, &li) in self.linear.iter().enumerate() {
            if x[i] {
                v += li;
            }
        }
        for &((i, j), c) in &self.quadratic {
            if x[i] && x[j] {
                v += c;
            }
        }
        v
    }
}

/// A single constraint violation in a feasibility report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConstraintViolation {
    /// Constraint label.
    pub label: String,
    /// Signed violation magnitude.
    pub amount: f64,
}

/// Result of checking a candidate assignment against all constraints.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeasibilityReport {
    /// True iff no constraint is violated beyond tolerance.
    pub feasible: bool,
    /// All violations (empty when feasible).
    pub violations: Vec<ConstraintViolation>,
}

/// The unified optimization-problem contract.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OptimizationProblem {
    /// Number of binary decision variables.
    pub num_vars: usize,
    /// Optional variable names (length `num_vars` if present).
    pub var_names: Vec<String>,
    /// The objective.
    pub objective: Objective,
    /// Linear constraints.
    pub constraints: Vec<LinearConstraint>,
}

impl OptimizationProblem {
    /// Builds a problem, validating all dimensions.
    ///
    /// # Errors
    /// Returns [`AtlasError::Dimension`] if any coefficient vector length does
    /// not match `num_vars`, or [`AtlasError::IndexOutOfRange`] for an
    /// out-of-range quadratic index.
    pub fn new(
        num_vars: usize,
        var_names: Vec<String>,
        objective: Objective,
        constraints: Vec<LinearConstraint>,
    ) -> Result<Self> {
        if objective.linear.len() != num_vars {
            return Err(AtlasError::Dimension {
                context: "objective.linear".into(),
                expected: num_vars,
                actual: objective.linear.len(),
            });
        }
        for &((i, j), _) in &objective.quadratic {
            if i >= num_vars {
                return Err(AtlasError::IndexOutOfRange {
                    index: i,
                    num: num_vars,
                });
            }
            if j >= num_vars {
                return Err(AtlasError::IndexOutOfRange {
                    index: j,
                    num: num_vars,
                });
            }
            if i > j {
                return Err(AtlasError::InvalidArgument(format!(
                    "quadratic term ({i},{j}) must have i <= j"
                )));
            }
        }
        if !var_names.is_empty() && var_names.len() != num_vars {
            return Err(AtlasError::Dimension {
                context: "var_names".into(),
                expected: num_vars,
                actual: var_names.len(),
            });
        }
        for c in &constraints {
            if c.coeffs.len() != num_vars {
                return Err(AtlasError::Dimension {
                    context: format!("constraint '{}'", c.label),
                    expected: num_vars,
                    actual: c.coeffs.len(),
                });
            }
        }
        Ok(Self {
            num_vars,
            var_names,
            objective,
            constraints,
        })
    }

    /// Evaluates the objective for an assignment.
    #[must_use]
    pub fn evaluate(&self, x: &[bool]) -> f64 {
        self.objective.evaluate(x)
    }

    /// Checks feasibility of a candidate assignment within `tol`.
    #[must_use]
    pub fn feasibility(&self, x: &[bool], tol: f64) -> FeasibilityReport {
        let mut violations = Vec::new();
        for c in &self.constraints {
            let v = c.violation(x);
            if v > tol {
                violations.push(ConstraintViolation {
                    label: c.label.clone(),
                    amount: v,
                });
            }
        }
        FeasibilityReport {
            feasible: violations.is_empty(),
            violations,
        }
    }
}
