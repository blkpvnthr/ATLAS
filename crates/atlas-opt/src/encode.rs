//! Encode a constrained [`OptimizationProblem`] into an unconstrained QUBO.
//!
//! Strategy:
//! - Maximization objectives are negated to a minimization.
//! - Each equality constraint `Σ c_i x_i = b` contributes a penalty
//!   `P·(Σ c_i x_i - b)^2`.
//! - Each inequality `Σ c_i x_i ≤ b` (resp. `≥`) gains binary **slack**
//!   variables encoding an integer `s ∈ [0, b - lhs_min]` so the constraint
//!   becomes the equality `Σ c_i x_i + s = b`, then the same quadratic penalty
//!   is applied.
//!
//! Slack uses the exact binary expansion of Lucas (2014): coefficients
//! `1, 2, 4, …, 2^{k-1}, (M - (2^k - 1))` represent every integer in `[0, M]`.
//!
//! The returned [`Encoding`] records how many variables are "original" so a
//! solver's extended assignment can be projected back to the decision variables.

use std::collections::BTreeMap;

use atlas_core::{AtlasError, OptimizationProblem, Relation, Result, Sense};

use crate::qubo::Qubo;

/// Configuration for QUBO encoding.
#[derive(Debug, Clone, Default)]
pub struct EncodeConfig {
    /// Penalty weight `P`. If `None`, a safe default is derived from the
    /// objective's coefficient magnitudes so that any constraint violation
    /// outweighs any objective gain.
    pub penalty: Option<f64>,
}

/// Metadata describing a QUBO encoding of a constrained problem.
#[derive(Debug, Clone)]
pub struct Encoding {
    /// The QUBO over the extended variable set (original vars first, then slack).
    pub qubo: Qubo,
    /// Number of original decision variables (the first `num_original` QUBO vars).
    pub num_original: usize,
    /// Penalty weight actually used.
    pub penalty: f64,
}

impl Encoding {
    /// Projects an extended QUBO assignment onto the original decision variables.
    #[must_use]
    pub fn project(&self, extended: &[bool]) -> Vec<bool> {
        extended[..self.num_original].to_vec()
    }
}

/// Binary slack coefficients covering integers `[0, m]` exactly (`m >= 0`).
fn slack_coeffs(m: i64) -> Vec<f64> {
    if m <= 0 {
        return Vec::new();
    }
    let mut coeffs = Vec::new();
    let mut acc: i64 = 0;
    let mut p: i64 = 1;
    // Add powers of two while they fit strictly within the remaining budget.
    while acc + p <= m {
        coeffs.push(p as f64);
        acc += p;
        p <<= 1;
    }
    // Final coefficient closes the gap so the sum reaches exactly `m`.
    if acc < m {
        coeffs.push((m - acc) as f64);
    }
    coeffs
}

/// Encodes a problem into a QUBO.
///
/// # Errors
/// - [`AtlasError::InvalidArgument`] if an inequality constraint has a
///   non-integer coefficient or right-hand side (binary slack requires integer
///   data for an exact encoding), or if a derived slack range is negative.
pub fn encode(problem: &OptimizationProblem, cfg: &EncodeConfig) -> Result<Encoding> {
    let n0 = problem.num_vars;

    // Derive a safe penalty if not supplied: sum of absolute objective
    // coefficients plus one guarantees a single violated unit penalty exceeds
    // the entire objective range.
    let penalty = cfg.penalty.unwrap_or_else(|| {
        let mut m = 1.0;
        m += problem
            .objective
            .linear
            .iter()
            .map(|v| v.abs())
            .sum::<f64>();
        m += problem
            .objective
            .quadratic
            .iter()
            .map(|(_, v)| v.abs())
            .sum::<f64>();
        m += problem.objective.constant.abs();
        // Scale up generously to dominate quadratic cross terms.
        2.0 * m + 1.0
    });

    // First pass: compute slack variable layout.
    // Each extended index beyond n0 is a slack bit. For each constraint we store
    // (coeffs over *extended* vars, rhs) of the equality to penalize.
    let mut next_var = n0;
    // (extended coeffs, rhs)
    let mut equalities: Vec<(BTreeMap<usize, f64>, f64)> = Vec::new();

    for c in &problem.constraints {
        let mut row: BTreeMap<usize, f64> = BTreeMap::new();
        for (i, &coeff) in c.coeffs.iter().enumerate() {
            if coeff != 0.0 {
                row.insert(i, coeff);
            }
        }
        match c.relation {
            Relation::Eq => {
                equalities.push((row, c.rhs));
            }
            Relation::Le | Relation::Ge => {
                // Normalize to `Σ a_i x_i ≤ R` form.
                // For Ge (`lhs ≥ rhs`), multiply by -1: `-lhs ≤ -rhs`.
                let sign = if matches!(c.relation, Relation::Ge) {
                    -1.0
                } else {
                    1.0
                };
                let mut arow: BTreeMap<usize, f64> = BTreeMap::new();
                for (&i, &v) in &row {
                    arow.insert(i, sign * v);
                }
                let rhs = sign * c.rhs;
                // Minimum achievable lhs (all negative-coefficient vars set to 1).
                let lhs_min: f64 = arow.values().filter(|v| **v < 0.0).sum();
                let slack_max = rhs - lhs_min; // s ∈ [0, slack_max]
                check_integer(&arow, rhs, &c.label)?;
                let slack_max_i = slack_max.round() as i64;
                if slack_max_i < 0 {
                    return Err(AtlasError::InvalidArgument(format!(
                        "constraint '{}' is infeasible (slack range negative: {slack_max})",
                        c.label
                    )));
                }
                let coeffs = slack_coeffs(slack_max_i);
                for sc in coeffs {
                    arow.insert(next_var, sc);
                    next_var += 1;
                }
                equalities.push((arow, rhs));
            }
        }
    }

    let n_ext = next_var;
    let mut qubo = Qubo::zeros(n_ext);

    // Objective (sign-adjusted for maximization).
    let sgn = match problem.objective.sense {
        Sense::Minimize => 1.0,
        Sense::Maximize => -1.0,
    };
    qubo.add_offset(sgn * problem.objective.constant);
    for (i, &li) in problem.objective.linear.iter().enumerate() {
        qubo.add_linear(i, sgn * li)?;
    }
    for &((i, j), c) in &problem.objective.quadratic {
        qubo.add_quadratic(i, j, sgn * c)?;
    }

    // Penalties: P·(Σ a_k z_k - b)^2 expanded with z_k^2 = z_k.
    for (row, b) in &equalities {
        // Diagonal / linear: a_k^2 - 2 b a_k, scaled by P.
        for (&k, &ak) in row {
            qubo.add_linear(k, penalty * (ak * ak - 2.0 * b * ak))?;
        }
        // Cross terms: 2 a_i a_j, scaled by P.
        let entries: Vec<(usize, f64)> = row.iter().map(|(&k, &v)| (k, v)).collect();
        for a in 0..entries.len() {
            for bb in (a + 1)..entries.len() {
                let (ki, ai) = entries[a];
                let (kj, aj) = entries[bb];
                qubo.add_quadratic(ki, kj, penalty * 2.0 * ai * aj)?;
            }
        }
        // Constant: P·b^2.
        qubo.add_offset(penalty * b * b);
    }

    Ok(Encoding {
        qubo,
        num_original: n0,
        penalty,
    })
}

fn check_integer(row: &BTreeMap<usize, f64>, rhs: f64, label: &str) -> Result<()> {
    let is_int = |v: f64| (v - v.round()).abs() < 1e-9;
    for &v in row.values() {
        if !is_int(v) {
            return Err(AtlasError::InvalidArgument(format!(
                "inequality constraint '{label}' requires integer coefficients for exact binary slack (got {v})"
            )));
        }
    }
    if !is_int(rhs) {
        return Err(AtlasError::InvalidArgument(format!(
            "inequality constraint '{label}' requires an integer right-hand side (got {rhs})"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slack_coeffs_cover_range_exactly() {
        for m in 0..=40i64 {
            let coeffs = slack_coeffs(m);
            // Every integer in [0, m] must be representable as a subset sum.
            let total: i64 = coeffs.iter().map(|c| *c as i64).sum();
            assert_eq!(total, m, "coeffs must sum to m for m={m}");
            let mut reachable = vec![false; (m + 1) as usize];
            reachable[0] = true;
            for &c in &coeffs {
                let c = c as i64;
                for v in (0..=m).rev() {
                    if reachable[v as usize] && v + c <= m {
                        reachable[(v + c) as usize] = true;
                    }
                }
            }
            assert!(
                reachable.iter().all(|&r| r),
                "not all integers reachable for m={m}"
            );
        }
    }
}
