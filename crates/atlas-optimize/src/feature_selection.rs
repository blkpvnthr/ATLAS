//! Domain-independent feature selection (§7) as a QUBO.
//!
//! The caller supplies relevance / redundancy / cost coefficients (computed from
//! *authorized training data only*). We maximize
//! `Σ relevance_i x_i − λ_red Σ_{i<j} redundancy_ij x_i x_j − λ_cost Σ cost_i x_i`
//! subject to an (optional) cardinality target, mandatory/excluded features, and
//! at-most-`limit` group constraints. This is encoded exactly as an energy
//! **minimization** QUBO (reusing `atlas-opt`), with cardinality and group
//! constraints as penalty terms (groups use binary slack for the ≤ inequality).

use atlas_opt::Qubo;

use crate::contract::FeatureSelectionSpec;

/// Layout of a feature-selection QUBO: feature vars `0..n` followed by appended
/// slack vars for group inequalities.
#[derive(Debug, Clone)]
pub struct FsLayout {
    /// Number of feature variables.
    pub n_features: usize,
    /// Total QUBO variables (features + slack).
    pub total_vars: usize,
}

/// A "big-M" dominating magnitude for hard mandatory/excluded enforcement,
/// derived from the coefficient scale so it always dominates.
fn big_m(spec: &FeatureSelectionSpec) -> f64 {
    let mut scale = 1.0f64;
    for &r in &spec.relevance {
        scale = scale.max(r.abs());
    }
    for &c in &spec.cost {
        scale = scale.max(c.abs());
    }
    for row in &spec.redundancy {
        for &v in row {
            scale = scale.max(v.abs());
        }
    }
    scale = scale.max(spec.lambda_redundancy.max(spec.lambda_cost));
    1.0e3 * (1.0 + scale) * (spec.relevance.len() as f64 + 1.0)
}

/// Builds the minimization QUBO for a feature-selection spec.
///
/// Returns the QUBO and its variable layout. Feature `i` selected ⇔ `x_i = 1`.
#[must_use]
pub fn build_qubo(spec: &FeatureSelectionSpec) -> (Qubo, FsLayout) {
    let n = spec.relevance.len();

    // Slack bits per group to encode Σ_members x + slack = limit (slack ∈ [0, limit]).
    let mut slack_bits: Vec<Vec<(usize, f64)>> = Vec::new(); // (var index, weight) per group
    let mut total = n;
    for g in &spec.groups {
        let limit = g.limit.min(g.members.len());
        let mut bits = Vec::new();
        let mut remaining = limit as i64;
        // Binary weights that sum to exactly `limit`.
        let mut w = 1i64;
        while remaining > 0 {
            let weight = w.min(remaining);
            bits.push((total, weight as f64));
            total += 1;
            remaining -= weight;
            w *= 2;
        }
        slack_bits.push(bits);
    }

    let mut q = Qubo::zeros(total);
    let bigm = big_m(spec);

    // Objective (negated to minimize): -relevance + λ_cost·cost on the diagonal.
    for i in 0..n {
        let mut lin = -spec.relevance[i];
        if i < spec.cost.len() {
            lin += spec.lambda_cost * spec.cost[i];
        }
        q.add_linear(i, lin).expect("linear in range");
    }
    // Redundancy penalty λ_red Σ_{i<j} red_ij x_i x_j.
    if spec.lambda_redundancy != 0.0 {
        for i in 0..n {
            if i >= spec.redundancy.len() {
                break;
            }
            for j in (i + 1)..n {
                if j >= spec.redundancy[i].len() {
                    break;
                }
                let r = spec.redundancy[i][j];
                if r != 0.0 {
                    q.add_quadratic(i, j, spec.lambda_redundancy * r)
                        .expect("quad in range");
                }
            }
        }
    }

    // Cardinality equality penalty λ_card (Σ x_i − k)².
    if let Some(k) = spec.cardinality {
        let lam = if spec.lambda_cardinality > 0.0 {
            spec.lambda_cardinality
        } else {
            // Default: dominate the objective so the target is respected.
            (big_m(spec) / (n as f64 + 1.0)).max(1.0)
        };
        add_equality_penalty(
            &mut q,
            &(0..n).map(|i| (i, 1.0)).collect::<Vec<_>>(),
            k as f64,
            lam,
        );
    }

    // Mandatory / excluded via big-M on the diagonal.
    for &i in &spec.mandatory {
        if i < n {
            q.add_linear(i, -bigm).expect("mandatory in range");
        }
    }
    for &i in &spec.excluded {
        if i < n {
            q.add_linear(i, bigm).expect("excluded in range");
        }
    }

    // Group ≤ limit: equality penalty Σ_members x + Σ slack = limit.
    for (g, bits) in spec.groups.iter().zip(slack_bits.iter()) {
        let limit = g.limit.min(g.members.len());
        let mut terms: Vec<(usize, f64)> = g.members.iter().map(|&m| (m, 1.0)).collect();
        terms.extend(bits.iter().copied());
        let lam = bigm / (g.members.len() as f64 + 1.0);
        add_equality_penalty(&mut q, &terms, limit as f64, lam);
    }

    (
        q,
        FsLayout {
            n_features: n,
            total_vars: total,
        },
    )
}

/// Adds `lambda * (Σ coeff_i x_i − target)²` to the QUBO (exact for binary x_i).
fn add_equality_penalty(q: &mut Qubo, terms: &[(usize, f64)], target: f64, lambda: f64) {
    if lambda == 0.0 {
        return;
    }
    // (Σ c_i x_i − t)² = Σ c_i² x_i + 2Σ_{i<j} c_i c_j x_i x_j − 2t Σ c_i x_i + t²
    // (uses x_i² = x_i).
    for (a, (i, ci)) in terms.iter().enumerate() {
        let lin = lambda * (ci * ci - 2.0 * target * ci);
        q.add_linear(*i, lin).expect("eq linear in range");
        for (j, cj) in terms.iter().skip(a + 1) {
            q.add_quadratic(*i, *j, lambda * 2.0 * ci * cj)
                .expect("eq quad in range");
        }
    }
    q.add_offset(lambda * target * target);
}

/// The TRUE feature-selection objective (higher is better) for a selected set —
/// independent of the QUBO energy, used for reporting and verification.
#[must_use]
pub fn objective_score(spec: &FeatureSelectionSpec, selected: &[bool]) -> f64 {
    let n = spec.relevance.len();
    let mut s = 0.0;
    for i in 0..n {
        if selected.get(i).copied().unwrap_or(false) {
            s += spec.relevance[i];
            if i < spec.cost.len() {
                s -= spec.lambda_cost * spec.cost[i];
            }
        }
    }
    if spec.lambda_redundancy != 0.0 {
        for i in 0..n {
            if !selected.get(i).copied().unwrap_or(false) || i >= spec.redundancy.len() {
                continue;
            }
            for j in (i + 1)..n {
                if selected.get(j).copied().unwrap_or(false) && j < spec.redundancy[i].len() {
                    s -= spec.lambda_redundancy * spec.redundancy[i][j];
                }
            }
        }
    }
    s
}

/// Checks the hard constraints on a selected set; returns `(all_ok, reports)`
/// as `(name, satisfied, detail)` tuples.
#[must_use]
pub fn check_constraints(
    spec: &FeatureSelectionSpec,
    selected: &[bool],
) -> (bool, Vec<(String, bool, String)>) {
    let mut reports = Vec::new();
    let count = selected
        .iter()
        .take(spec.relevance.len())
        .filter(|&&b| b)
        .count();

    if let Some(k) = spec.cardinality {
        let ok = count == k;
        reports.push((
            "cardinality".into(),
            ok,
            format!("selected {count}, target {k}"),
        ));
    }
    for &i in &spec.mandatory {
        let ok = selected.get(i).copied().unwrap_or(false);
        reports.push((
            "mandatory".into(),
            ok,
            format!("feature {i} must be selected"),
        ));
    }
    for &i in &spec.excluded {
        let ok = !selected.get(i).copied().unwrap_or(false);
        reports.push((
            "excluded".into(),
            ok,
            format!("feature {i} must be excluded"),
        ));
    }
    for (gi, g) in spec.groups.iter().enumerate() {
        let c = g
            .members
            .iter()
            .filter(|&&m| selected.get(m).copied().unwrap_or(false))
            .count();
        let ok = c <= g.limit;
        reports.push((
            format!("group[{gi}]"),
            ok,
            format!("selected {c} of group, limit {}", g.limit),
        ));
    }
    let all_ok = reports.iter().all(|(_, ok, _)| *ok);
    (all_ok, reports)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract::GroupConstraint;
    use atlas_opt::{BruteForce, ClassicalSolver};

    fn solve_exact(q: &Qubo) -> Vec<bool> {
        BruteForce { max_vars: 24 }.solve(q).unwrap().assignment
    }

    #[test]
    fn selects_relevant_over_irrelevant() {
        // 3 features, only #1 relevant, no constraints → select exactly {1}.
        let spec = FeatureSelectionSpec {
            relevance: vec![0.1, 5.0, 0.2],
            redundancy: vec![],
            cost: vec![],
            lambda_redundancy: 0.0,
            lambda_cost: 0.0,
            cardinality: None,
            lambda_cardinality: 0.0,
            mandatory: vec![],
            excluded: vec![],
            groups: vec![],
        };
        let (q, _) = build_qubo(&spec);
        let x = solve_exact(&q);
        assert!(x[1], "most relevant feature must be selected");
        // Features with positive relevance are all selected when unconstrained.
        assert_eq!(x[..3].iter().filter(|&&b| b).count(), 3);
    }

    #[test]
    fn redundancy_penalty_drops_a_correlated_duplicate() {
        // Features 0 and 1 are near-duplicates (high redundancy); keep one.
        let spec = FeatureSelectionSpec {
            relevance: vec![1.0, 1.0, 0.9],
            redundancy: vec![
                vec![0.0, 10.0, 0.0],
                vec![10.0, 0.0, 0.0],
                vec![0.0, 0.0, 0.0],
            ],
            cost: vec![],
            lambda_redundancy: 1.0,
            lambda_cost: 0.0,
            cardinality: None,
            lambda_cardinality: 0.0,
            mandatory: vec![],
            excluded: vec![],
            groups: vec![],
        };
        let (q, _) = build_qubo(&spec);
        let x = solve_exact(&q);
        assert!(!(x[0] && x[1]), "should not keep both redundant features");
        assert!(x[2], "independent relevant feature kept");
    }

    #[test]
    fn cardinality_is_respected() {
        let spec = FeatureSelectionSpec {
            relevance: vec![1.0, 0.9, 0.8, 0.7, 0.6],
            redundancy: vec![],
            cost: vec![],
            lambda_redundancy: 0.0,
            lambda_cost: 0.0,
            cardinality: Some(2),
            lambda_cardinality: 100.0,
            mandatory: vec![],
            excluded: vec![],
            groups: vec![],
        };
        let (q, layout) = build_qubo(&spec);
        let x = solve_exact(&q);
        let (ok, _) = check_constraints(&spec, &x);
        assert!(ok, "cardinality must hold");
        assert_eq!(x[..layout.n_features].iter().filter(|&&b| b).count(), 2);
        // The two highest-relevance features.
        assert!(x[0] && x[1]);
    }

    #[test]
    fn mandatory_and_excluded_are_hard() {
        let spec = FeatureSelectionSpec {
            relevance: vec![0.01, 0.01, 5.0],
            redundancy: vec![],
            cost: vec![],
            lambda_redundancy: 0.0,
            lambda_cost: 0.0,
            cardinality: None,
            lambda_cardinality: 0.0,
            mandatory: vec![0], // force the near-useless feature 0
            excluded: vec![2],  // ban the very useful feature 2
            groups: vec![],
        };
        let (q, _) = build_qubo(&spec);
        let x = solve_exact(&q);
        assert!(x[0], "mandatory feature forced on");
        assert!(!x[2], "excluded feature forced off");
    }

    #[test]
    fn group_at_most_limit_holds() {
        // Group {0,1,2} may select at most 1, all equally relevant.
        let spec = FeatureSelectionSpec {
            relevance: vec![1.0, 1.0, 1.0, 1.0],
            redundancy: vec![],
            cost: vec![],
            lambda_redundancy: 0.0,
            lambda_cost: 0.0,
            cardinality: None,
            lambda_cardinality: 0.0,
            mandatory: vec![],
            excluded: vec![],
            groups: vec![GroupConstraint {
                members: vec![0, 1, 2],
                limit: 1,
            }],
        };
        let (q, _) = build_qubo(&spec);
        let x = solve_exact(&q);
        let (ok, reports) = check_constraints(&spec, &x);
        assert!(ok, "group ≤1 must hold: {reports:?}");
        assert!(x[3], "ungrouped relevant feature still selected");
        assert!(x[..3].iter().filter(|&&b| b).count() <= 1);
    }
}
