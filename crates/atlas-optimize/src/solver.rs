//! Adaptive classical solver dispatch (§10) + the top-level [`solve`] entry.
//!
//! Chooses among exact enumeration, a greedy baseline, and simulated annealing
//! based on problem size and the caller's `permitted_algorithms`, records the
//! selection rationale, and (where an exact reference is affordable) reports a
//! genuine optimality gap. No quantum computation is the default — it is chosen
//! only when explicitly requested and affordable.

use atlas_algorithms::{qaoa::NullObserver, Qaoa, StatevectorBackend, VariationalMethod};
use atlas_opt::{qubo_to_ising, BruteForce, ClassicalSolver, Qubo, SimulatedAnnealing};
use serde_json::json;

use crate::contract::{
    Convergence, Objective, ObjectiveSense, OptimizationRequest, OptimizationResult,
    TrajectoryPoint, CONTRACT_VERSION,
};
use crate::feature_selection::{build_qubo, check_constraints, objective_score};

/// Max variable count for exact enumeration (2^N energies).
const EXACT_MAX_VARS: usize = 20;

/// Greedy QUBO minimizer: start all-false, repeatedly flip the single bit that
/// most decreases energy until no single flip improves (a local optimum).
fn greedy_minimize(q: &Qubo) -> Vec<bool> {
    let n = q.n;
    let mut x = vec![false; n];
    let mut e = q.energy(&x);
    loop {
        let mut best_delta = 0.0;
        let mut best_bit = None;
        for b in 0..n {
            x[b] = !x[b];
            let e_new = q.energy(&x);
            x[b] = !x[b];
            let delta = e_new - e;
            if delta < best_delta - 1e-12 {
                best_delta = delta;
                best_bit = Some(b);
            }
        }
        match best_bit {
            Some(b) => {
                x[b] = !x[b];
                e += best_delta;
            }
            None => break,
        }
    }
    x
}

/// A QUBO solve outcome.
struct QuboSolve {
    assignment: Vec<bool>,
    algorithm: String,
    rationale: String,
    convergence: Convergence,
    trajectory: Vec<TrajectoryPoint>,
    optimality_gap: Option<f64>,
    /// Final/best continuous parameter vector (e.g. QAOA angles), if any.
    best_params: Option<Vec<f64>>,
    /// Termination reason reported by the algorithm, if any.
    termination_reason: Option<String>,
}

/// Solves a QUBO (minimization) with adaptive algorithm selection.
fn solve_qubo(q: &Qubo, req: &OptimizationRequest) -> QuboSolve {
    let permitted = &req.permitted_algorithms;
    let allow = |a: &str| permitted.is_empty() || permitted.iter().any(|p| p == a);
    let seed = req.seed.unwrap_or(0xA7_1A5);

    // Exact reference when affordable (used both as a solver and a gap oracle).
    let exact = if q.n <= EXACT_MAX_VARS {
        BruteForce {
            max_vars: EXACT_MAX_VARS,
        }
        .solve(q)
        .ok()
        .map(|s| (s.assignment, s.energy))
    } else {
        None
    };

    if allow("exact") {
        if let Some((assignment, _)) = exact.clone() {
            return QuboSolve {
                assignment,
                algorithm: "exact".into(),
                rationale: format!(
                    "n={} ≤ {EXACT_MAX_VARS}: exact enumeration yields a proven optimum",
                    q.n
                ),
                convergence: Convergence::Optimal,
                trajectory: vec![],
                optimality_gap: Some(0.0),
                best_params: None,
                termination_reason: Some("exact_enumeration_complete".into()),
            };
        }
    }

    // Quantum: QAOA (p=1) on the native statevector simulator. Opt-in and
    // bounded by qubit count; compared against the exact oracle when available.
    const QAOA_MAX_QUBITS: usize = 12;
    if allow("qaoa") && q.n <= QAOA_MAX_QUBITS {
        let ising = qubo_to_ising(q);
        let qa = Qaoa {
            depth: 1,
            ..Default::default()
        };
        if let Ok(res) = qa.run(&ising, &StatevectorBackend, &mut NullObserver) {
            let assignment = res.best_bitstring;
            let e = q.energy(&assignment);
            let gap = exact.as_ref().map(|(_, ee)| {
                let denom = ee.abs().max(1.0);
                ((e - ee) / denom).abs()
            });
            // Derivative-free (Nelder–Mead): no per-iteration gradient norm.
            let trajectory = res
                .convergence
                .iter()
                .enumerate()
                .map(|(i, &v)| TrajectoryPoint {
                    iter: i as u64,
                    objective: v,
                    gradient_norm: None,
                })
                .collect();
            return QuboSolve {
                assignment,
                algorithm: "qaoa".into(),
                rationale: format!(
                    "QAOA p=1 on QUBO→Ising via native statevector ({} qubits); compared to exact where affordable",
                    q.n
                ),
                convergence: Convergence::Converged,
                trajectory,
                optimality_gap: gap,
                best_params: Some(res.best_params),
                termination_reason: Some(format!(
                    "nelder_mead_finished ({} iterations, diff={})",
                    res.convergence.len(),
                    res.diff_method
                )),
            };
        }
    }

    // Quantum: QAOA (p=1) optimized by GRADIENT DESCENT using exact
    // parameter-shift gradients. Opt-in via the `qaoa_gradient` algorithm id.
    // This path genuinely computes a per-iteration gradient norm.
    if allow("qaoa_gradient") && q.n <= QAOA_MAX_QUBITS {
        let ising = qubo_to_ising(q);
        let qa = Qaoa {
            depth: 1,
            method: VariationalMethod::GradientDescent {
                learning_rate: 0.1,
                steps: 80,
            },
            ..Default::default()
        };
        if let Ok(res) = qa.run(&ising, &StatevectorBackend, &mut NullObserver) {
            let assignment = res.best_bitstring;
            let e = q.energy(&assignment);
            let gap = exact.as_ref().map(|(_, ee)| {
                let denom = ee.abs().max(1.0);
                ((e - ee) / denom).abs()
            });
            // Parameter-shift: surface the genuine per-iteration gradient norm.
            let trajectory = res
                .convergence
                .iter()
                .enumerate()
                .map(|(i, &v)| TrajectoryPoint {
                    iter: i as u64,
                    objective: v,
                    gradient_norm: res.grad_norm_trace.get(i).copied(),
                })
                .collect();
            let termination_reason = match res.grad_norm_trace.last() {
                Some(&g) if g < 1e-8 => "gradient_converged".to_string(),
                Some(_) => "max_steps_reached".to_string(),
                None => "no_iterations".to_string(),
            };
            return QuboSolve {
                assignment,
                algorithm: "qaoa_gradient".into(),
                rationale: format!(
                    "QAOA p=1 gradient descent (parameter-shift, diff={}) on QUBO→Ising via native statevector ({} qubits)",
                    res.diff_method, q.n
                ),
                convergence: Convergence::Converged,
                trajectory,
                optimality_gap: gap,
                best_params: Some(res.best_params),
                termination_reason: Some(termination_reason),
            };
        }
    }

    if allow("simulated_annealing") {
        let sa = SimulatedAnnealing {
            seed,
            ..Default::default()
        };
        let sol = sa.solve(q).expect("SA always returns");
        let gap = exact.as_ref().map(|(_, ee)| {
            let denom = ee.abs().max(1.0);
            ((sol.energy - ee) / denom).abs()
        });
        return QuboSolve {
            assignment: sol.assignment,
            algorithm: "simulated_annealing".into(),
            rationale: if q.n > EXACT_MAX_VARS {
                format!(
                    "n={} exceeds exact threshold {EXACT_MAX_VARS}: SA heuristic",
                    q.n
                )
            } else {
                "simulated annealing requested".into()
            },
            convergence: Convergence::Converged,
            trajectory: vec![TrajectoryPoint {
                iter: sa.sweeps as u64,
                objective: sol.energy,
                gradient_norm: None,
            }],
            optimality_gap: gap,
            best_params: None,
            termination_reason: Some(format!("simulated_annealing_complete ({} sweeps)", sa.sweeps)),
        };
    }

    // Greedy fallback (always available).
    let assignment = greedy_minimize(q);
    let e = q.energy(&assignment);
    let gap = exact.as_ref().map(|(_, ee)| {
        let denom = ee.abs().max(1.0);
        ((e - ee) / denom).abs()
    });
    QuboSolve {
        assignment,
        algorithm: "greedy".into(),
        rationale: "greedy single-flip local search (baseline)".into(),
        convergence: Convergence::Converged,
        trajectory: vec![TrajectoryPoint {
            iter: 0,
            objective: e,
            gradient_norm: None,
        }],
        optimality_gap: gap,
        best_params: None,
        termination_reason: Some("greedy_local_optimum".into()),
    }
}

/// Euclidean projection of `v` onto the probability simplex {w ≥ 0, Σw = 1}.
fn project_simplex(v: &[f64]) -> Vec<f64> {
    let mut u = v.to_vec();
    u.sort_by(|a, b| b.partial_cmp(a).unwrap());
    let mut css = 0.0;
    let mut theta = 0.0;
    for (j, &uj) in u.iter().enumerate() {
        css += uj;
        let t = (css - 1.0) / (j as f64 + 1.0);
        if uj - t > 0.0 {
            theta = t;
        }
    }
    v.iter().map(|&vi| (vi - theta).max(0.0)).collect()
}

/// The top-level optimization entry (§5/§6). Pure, deterministic given `seed`.
#[must_use]
pub fn solve(req: &OptimizationRequest) -> OptimizationResult {
    let mut result = OptimizationResult {
        contract: CONTRACT_VERSION.into(),
        workload: req.workload,
        selected_algorithm: String::new(),
        selection_rationale: String::new(),
        solution: json!(null),
        objective_value: 0.0,
        constraints_satisfied: true,
        constraint_reports: vec![],
        convergence: Convergence::Failed,
        trajectory: vec![],
        optimality_gap: None,
        runtime_ms: 0,
        backend: "rust.native".into(),
        cost_usd: 0.0,
        provenance: "deterministic classical optimization (CPU, exact simulation of the objective)".into(),
        qualification_note: "Reports numerical correctness and optimization quality only. Downstream PREDICTIVE performance is NOT measured by ATLAS (caller's responsibility).".into(),
        best_params: None,
        termination_reason: None,
    };

    match &req.objective {
        Objective::FeatureSelection(spec) => {
            let (q, layout) = build_qubo(spec);
            let s = solve_qubo(&q, req);
            let selected: Vec<bool> = s.assignment[..layout.n_features].to_vec();
            let score = objective_score(spec, &selected);
            let (ok, reports) = check_constraints(spec, &selected);
            let chosen: Vec<usize> = selected
                .iter()
                .enumerate()
                .filter_map(|(i, &b)| b.then_some(i))
                .collect();
            result.selected_algorithm = s.algorithm;
            result.selection_rationale = s.rationale;
            result.solution = json!({ "selected_features": chosen, "mask": selected });
            result.objective_value = score;
            result.constraints_satisfied = ok;
            result.constraint_reports = reports
                .into_iter()
                .map(
                    |(name, satisfied, detail)| crate::contract::ConstraintReport {
                        name,
                        satisfied,
                        detail,
                    },
                )
                .collect();
            result.convergence = s.convergence;
            result.trajectory = s.trajectory;
            result.optimality_gap = s.optimality_gap;
            result.best_params = s.best_params;
            result.termination_reason = s.termination_reason;
        }
        Objective::Qubo {
            linear,
            quadratic,
            sense,
        } => {
            let n = linear.len();
            let mut q = Qubo::zeros(n);
            let sign = if *sense == ObjectiveSense::Maximize {
                -1.0
            } else {
                1.0
            };
            for (i, &l) in linear.iter().enumerate() {
                q.add_linear(i, sign * l).expect("linear in range");
            }
            for &(i, j, v) in quadratic {
                q.add_quadratic(i, j, sign * v).expect("quad in range");
            }
            let s = solve_qubo(&q, req);
            // Report the objective in the caller's sense (undo the sign).
            let energy = q.energy(&s.assignment);
            result.selected_algorithm = s.algorithm;
            result.selection_rationale = s.rationale;
            result.solution = json!({ "assignment": s.assignment });
            result.objective_value = sign * energy;
            result.convergence = s.convergence;
            result.trajectory = s.trajectory;
            result.optimality_gap = s.optimality_gap;
            result.best_params = s.best_params;
            result.termination_reason = s.termination_reason;
        }
        Objective::ExpertWeight(spec) => {
            let (w, obj, traj) = solve_expert_weight(spec, req.seed.unwrap_or(0));
            let sum: f64 = w.iter().sum();
            result.selected_algorithm = "projected_gradient_simplex".into();
            result.selection_rationale =
                "convex simplex-constrained quadratic: projected gradient descent".into();
            result.solution = json!({ "weights": w });
            result.objective_value = obj;
            result.constraints_satisfied = (sum - 1.0).abs() < 1e-6;
            result.constraint_reports = vec![crate::contract::ConstraintReport {
                name: "simplex".into(),
                satisfied: (sum - 1.0).abs() < 1e-6,
                detail: format!("Σw = {sum:.6} (target 1.0), w ≥ 0"),
            }];
            result.convergence = Convergence::Converged;
            result.trajectory = traj;
        }
        Objective::Registered { handler, params } => {
            return solve_registered(req, handler, params, result);
        }
        Objective::Continuous { spec } => {
            let c = crate::continuous::solve_continuous(spec, req.seed.unwrap_or(0));
            result.selected_algorithm = "nelder_mead_multistart".into();
            result.selection_rationale =
                "multi-restart Nelder–Mead on a declared continuous form".into();
            result.solution = json!({ "x": c.x });
            result.objective_value = c.value;
            result.optimality_gap = c.optimality_gap;
            result.convergence = if c.optimality_gap.map(|g| g < 1e-6).unwrap_or(false) {
                Convergence::Optimal
            } else {
                Convergence::Converged
            };
            result.trajectory = c
                .trajectory
                .iter()
                .enumerate()
                .map(|(i, &v)| TrajectoryPoint {
                    iter: i as u64,
                    objective: v,
                    gradient_norm: None,
                })
                .collect();
            result.constraints_satisfied = true;
        }
        Objective::MultiObjective { spec } => {
            let mo = crate::multi_objective::solve(spec);
            result.selected_algorithm = "exact_pareto_enumeration".into();
            result.selection_rationale =
                "exact binary enumeration → true non-dominated (Pareto) front".into();
            result.solution = json!({
                "pareto_front": mo.front,
                "feasible_count": mo.feasible_count,
                "objective_spread": mo.objective_spread,
            });
            result.objective_value = mo.front.len() as f64;
            result.constraints_satisfied = mo.feasible;
            result.convergence = if mo.feasible {
                Convergence::Optimal
            } else {
                Convergence::Failed
            };
            result.qualification_note =
                "A Pareto-optimal (non-dominated) point is only a trade-off — NOT profitable or scientifically qualified by itself.".into();
        }
    }

    result
}

/// Projected-gradient solver for the expert-weight simplex QP.
fn solve_expert_weight(
    spec: &crate::contract::ExpertWeightSpec,
    _seed: u64,
) -> (Vec<f64>, f64, Vec<TrajectoryPoint>) {
    let m = spec.mean_skill.len();
    let obj = |w: &[f64]| -> f64 {
        // f = λ wᵀΣw − μᵀw   (minimize).
        let mut quad = 0.0;
        for i in 0..m {
            for j in 0..m {
                quad += w[i] * spec.covariance[i][j] * w[j];
            }
        }
        let lin: f64 = (0..m).map(|i| spec.mean_skill[i] * w[i]).sum();
        spec.lambda_risk * quad - lin
    };
    let mut w = vec![1.0 / m as f64; m];
    let eta = 0.05;
    let mut traj = Vec::new();
    for it in 0..400 {
        let mut grad = vec![0.0; m];
        for i in 0..m {
            let mut gq = 0.0;
            for j in 0..m {
                gq += spec.covariance[i][j] * w[j];
            }
            grad[i] = spec.lambda_risk * 2.0 * gq - spec.mean_skill[i];
        }
        let step: Vec<f64> = (0..m).map(|i| w[i] - eta * grad[i]).collect();
        w = project_simplex(&step);
        if it % 40 == 0 {
            traj.push(TrajectoryPoint {
                iter: it,
                objective: obj(&w),
                gradient_norm: None,
            });
        }
    }
    let f = obj(&w);
    traj.push(TrajectoryPoint {
        iter: 400,
        objective: f,
        gradient_norm: None,
    });
    (w, f, traj)
}

/// Registered synthetic benchmarks (positive controls with known optima).
fn solve_registered(
    req: &OptimizationRequest,
    handler: &str,
    params: &serde_json::Value,
    mut result: OptimizationResult,
) -> OptimizationResult {
    match handler {
        "max_cut_ring" => {
            // Ring MaxCut on n nodes: QUBO with a known optimum (cut = n for even n).
            let n = params.get("n").and_then(|v| v.as_u64()).unwrap_or(6) as usize;
            let mut linear = vec![0.0; n];
            let mut quad = Vec::new();
            // Maximize Σ_edges (x_i + x_j − 2 x_i x_j).
            for i in 0..n {
                let j = (i + 1) % n;
                let (a, b) = if i < j { (i, j) } else { (j, i) };
                linear[a] += 1.0;
                linear[b] += 1.0;
                quad.push((a, b, -2.0));
            }
            let sub = OptimizationRequest {
                objective: Objective::Qubo {
                    linear,
                    quadratic: quad,
                    sense: ObjectiveSense::Maximize,
                },
                ..req.clone()
            };
            let mut r = solve(&sub);
            r.provenance = format!("{} (positive control: ring MaxCut, n={n})", r.provenance);
            r.qualification_note =
                "Positive control with a known reference optimum (even-ring cut = n).".into();
            r
        }
        "sphere" => {
            // Discrete sphere: minimize Σ (x_i − c_i)² over a small integer grid.
            // Known optimum at the rounded center.
            let center: Vec<f64> = params
                .get("center")
                .and_then(|v| v.as_array())
                .map(|a| a.iter().filter_map(|x| x.as_f64()).collect())
                .unwrap_or_else(|| vec![0.3, -0.7, 1.2]);
            let best: Vec<i64> = center.iter().map(|c| c.round() as i64).collect();
            let obj: f64 = center
                .iter()
                .zip(&best)
                .map(|(c, &b)| (c - b as f64).powi(2))
                .sum();
            result.selected_algorithm = "exact_grid".into();
            result.selection_rationale =
                "separable integer sphere: per-coordinate rounding is exact".into();
            result.solution = serde_json::json!({ "point": best });
            result.objective_value = obj;
            result.convergence = Convergence::Optimal;
            result.optimality_gap = Some(0.0);
            result.provenance =
                "positive control: separable discrete sphere (known optimum)".into();
            result.qualification_note = "Positive control; exact per-coordinate optimum.".into();
            result
        }
        other => {
            result.convergence = Convergence::Failed;
            result.selection_rationale = format!("unknown registered handler '{other}'");
            result.qualification_note = "No such registered objective handler.".into();
            result
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract::{Budgets, ExpertWeightSpec, FeatureSelectionSpec, OptimizationKind};

    fn base(objective: Objective, kind: OptimizationKind) -> OptimizationRequest {
        OptimizationRequest {
            contract: CONTRACT_VERSION.into(),
            workload: kind,
            experiment_id: None,
            objective,
            permitted_algorithms: vec![],
            input_fingerprint: None,
            dataset_fingerprint: None,
            partition_metadata: json!(null),
            budgets: Budgets::default(),
            seed: Some(7),
            reproducibility: json!(null),
            idempotency_key: None,
        }
    }

    #[test]
    fn feature_selection_exact_is_optimal_and_zero_cost() {
        let spec = FeatureSelectionSpec {
            relevance: vec![0.1, 5.0, 0.2, 3.0],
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
        let r = solve(&base(
            Objective::FeatureSelection(spec),
            OptimizationKind::FeatureSelection,
        ));
        assert_eq!(r.selected_algorithm, "exact");
        assert_eq!(r.convergence, Convergence::Optimal);
        assert_eq!(r.optimality_gap, Some(0.0));
        assert!(r.constraints_satisfied);
        assert_eq!(r.cost_usd, 0.0);
        let sel = r.solution["selected_features"].as_array().unwrap();
        // Should pick the two most relevant: indices 1 and 3.
        assert_eq!(sel.len(), 2);
        assert!(sel.iter().any(|v| v == 1) && sel.iter().any(|v| v == 3));
    }

    #[test]
    fn sa_reports_optimality_gap_vs_exact() {
        let spec = FeatureSelectionSpec {
            relevance: vec![1.0, 0.9, 0.8, 0.7, 0.6, 0.5],
            redundancy: vec![],
            cost: vec![],
            lambda_redundancy: 0.0,
            lambda_cost: 0.0,
            cardinality: Some(3),
            lambda_cardinality: 50.0,
            mandatory: vec![],
            excluded: vec![],
            groups: vec![],
        };
        let mut req = base(
            Objective::FeatureSelection(spec),
            OptimizationKind::FeatureSelection,
        );
        req.permitted_algorithms = vec!["simulated_annealing".into()];
        let r = solve(&req);
        assert_eq!(r.selected_algorithm, "simulated_annealing");
        let gap = r.optimality_gap.expect("gap vs exact available");
        assert!((0.0..1.0).contains(&gap), "gap {gap}");
    }

    #[test]
    fn qaoa_feature_selection_matches_exact_on_identical_qubo() {
        // Three features with distinct positive relevance, no constraints:
        // the optimum selects all three. QAOA (p=1) on the same QUBO→Ising is
        // compared against the exact oracle; gap must be reported and small.
        let spec = FeatureSelectionSpec {
            relevance: vec![5.0, 3.0, 1.0],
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
        let mut req = base(
            Objective::FeatureSelection(spec),
            OptimizationKind::FeatureSelection,
        );
        req.permitted_algorithms = vec!["qaoa".into()];
        let r = solve(&req);
        assert_eq!(r.selected_algorithm, "qaoa");
        let gap = r.optimality_gap.expect("gap vs exact reported");
        assert!(gap <= 0.5, "QAOA gap vs exact {gap}");
        // QAOA should recover the all-selected optimum (objective 9.0).
        assert!(r.objective_value > 8.9, "objective {}", r.objective_value);
        assert!(!r.trajectory.is_empty(), "QAOA convergence trace present");
    }

    #[test]
    fn qaoa_gradient_surfaces_per_iteration_gradient_norm() {
        // A small QUBO solved by the QAOA parameter-shift gradient path.
        let req = {
            let mut r = base(
                Objective::Qubo {
                    linear: vec![-1.0, -1.0, -1.0],
                    quadratic: vec![(0, 1, 0.5), (1, 2, 0.5)],
                    sense: ObjectiveSense::Minimize,
                },
                OptimizationKind::Hyperparameter,
            );
            r.permitted_algorithms = vec!["qaoa_gradient".into()];
            r
        };
        let r = solve(&req);
        assert_eq!(r.selected_algorithm, "qaoa_gradient");
        // Trajectory present with objective values at each point.
        assert!(!r.trajectory.is_empty(), "gradient trajectory present");
        assert!(r.trajectory.iter().all(|p| p.objective.is_finite()));
        // Gradient norm is genuinely computed (non-null) on the parameter-shift path.
        let with_grad = r
            .trajectory
            .iter()
            .filter(|p| p.gradient_norm.is_some())
            .count();
        assert!(with_grad > 0, "parameter-shift path must report gradient_norm");
        assert!(r
            .trajectory
            .iter()
            .filter_map(|p| p.gradient_norm)
            .all(|g| g.is_finite() && g >= 0.0));
        // Best params (QAOA angles) and a termination reason are surfaced.
        let bp = r.best_params.expect("best_params present for QAOA");
        assert_eq!(bp.len(), 2, "p=1 QAOA has [gamma, beta]");
        assert!(r.termination_reason.is_some(), "termination_reason present");
    }

    #[test]
    fn qaoa_gradient_production_path_recovers_optimum_on_overshooting_instance() {
        // Reconstruct the deterministic random MaxCut `rand_maxcut_n8_s2` used by
        // the qualification harness — an instance on which the PRE-FIX fixed-step
        // gradient descent overshot and returned a wrong bitstring (optimality
        // gap ≈ 1.0). With the best-seen fix the production `solve` path must now
        // report a near-zero gap versus the exact oracle.
        use rand::{Rng, SeedableRng};
        use rand_chacha::ChaCha20Rng;
        let n = 8usize;
        let mut rng = ChaCha20Rng::seed_from_u64(1000 + n as u64 * 10 + 2);
        let mut linear = vec![0.0; n];
        let mut quad: Vec<(usize, usize, f64)> = Vec::new();
        for i in 0..n {
            for j in (i + 1)..n {
                if rng.gen::<f64>() < 0.5 {
                    linear[i] -= 1.0;
                    linear[j] -= 1.0;
                    quad.push((i, j, 2.0));
                }
            }
        }
        let mut req = base(
            Objective::Qubo {
                linear,
                quadratic: quad,
                sense: ObjectiveSense::Minimize,
            },
            OptimizationKind::Hyperparameter,
        );
        req.permitted_algorithms = vec!["qaoa_gradient".into()];
        let r = solve(&req);
        assert_eq!(r.selected_algorithm, "qaoa_gradient");
        let gap = r.optimality_gap.expect("gap vs exact available");
        assert!(
            gap < 1e-9,
            "qaoa_gradient should recover the exact optimum (gap {gap})"
        );
    }

    #[test]
    fn qaoa_nelder_mead_reports_best_params_but_no_gradient() {
        // The derivative-free default QAOA path: best_params present, but no
        // per-iteration gradient_norm.
        let spec = FeatureSelectionSpec {
            relevance: vec![5.0, 3.0, 1.0],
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
        let mut req = base(
            Objective::FeatureSelection(spec),
            OptimizationKind::FeatureSelection,
        );
        req.permitted_algorithms = vec!["qaoa".into()];
        let r = solve(&req);
        assert_eq!(r.selected_algorithm, "qaoa");
        assert!(r.best_params.is_some(), "QAOA surfaces best_params");
        assert!(r.termination_reason.is_some());
        assert!(
            r.trajectory.iter().all(|p| p.gradient_norm.is_none()),
            "derivative-free Nelder–Mead has no gradient_norm"
        );
    }

    #[test]
    fn registered_maxcut_hits_known_optimum() {
        let r = solve(&base(
            Objective::Registered {
                handler: "max_cut_ring".into(),
                params: json!({ "n": 6 }),
            },
            OptimizationKind::AlgorithmSelection,
        ));
        // Even ring: optimal cut = n = 6.
        assert!(
            (r.objective_value - 6.0).abs() < 1e-9,
            "cut {}",
            r.objective_value
        );
        assert_eq!(r.optimality_gap, Some(0.0));
    }

    #[test]
    fn expert_weight_beats_equal_weight_when_one_expert_dominates() {
        // Expert 0 is far more skilled and uncorrelated → weight concentrates on it.
        let spec = ExpertWeightSpec {
            mean_skill: vec![1.0, 0.1, 0.1],
            covariance: vec![
                vec![0.1, 0.0, 0.0],
                vec![0.0, 0.1, 0.0],
                vec![0.0, 0.0, 0.1],
            ],
            lambda_risk: 0.1,
            max_weight: None,
        };
        let r = solve(&base(
            Objective::ExpertWeight(spec),
            OptimizationKind::ExpertWeight,
        ));
        assert!(r.constraints_satisfied, "simplex must hold");
        let w = r.solution["weights"].as_array().unwrap();
        let w0 = w[0].as_f64().unwrap();
        assert!(
            w0 > 0.5,
            "dominant expert should get majority weight, got {w0}"
        );
    }
}
