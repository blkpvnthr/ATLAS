//! M6.1 — Quantum resource-optimization convergence.
//!
//! Formulates a resource problem (memory allocation) as a QUBO, maps it to an
//! Ising Hamiltonian, and solves it with **QAOA on the native Rust simulator**
//! ($0, local). The recovered allocation is compared against the exact dynamic
//! program to confirm the quantum path converges to the classical optimum on a
//! genuine resource-optimization workload. No external or billable execution.
//!
//! This closes the M6 "quantum formulation" gap for allocation; placement and
//! scheduling are QUBO-expressible by the same construction (classified PARTIAL
//! pending their own encoders).

use atlas_algorithms::{qaoa::NullObserver, Qaoa, StatevectorBackend};
use atlas_core::{LinearConstraint, Objective, OptimizationProblem, Relation, Sense, TOL};
use atlas_opt::{encode, qubo_to_ising, EncodeConfig};

use crate::allocation::{AllocItem, Allocation};

/// Solves memory allocation via QAOA (native simulator), returning the best
/// feasible allocation reconstructed from the final state.
///
/// # Errors
/// Propagates problem-construction / encoding / QAOA errors.
pub fn allocate_qaoa(
    items: &[AllocItem],
    budget: u64,
    depth: usize,
) -> atlas_core::Result<Allocation> {
    let n = items.len();
    // Maximize utility s.t. Σ mem_cost·x ≤ budget.
    let objective = Objective {
        linear: items.iter().map(|i| i.utility).collect(),
        quadratic: vec![],
        constant: 0.0,
        sense: Sense::Maximize,
    };
    let constraint = LinearConstraint {
        coeffs: items.iter().map(|i| i.mem_cost as f64).collect(),
        relation: Relation::Le,
        rhs: budget as f64,
        label: "memory-budget".into(),
    };
    let problem = OptimizationProblem::new(n, vec![], objective, vec![constraint])?;
    let encoding = encode(&problem, &EncodeConfig::default())?;
    let ising = qubo_to_ising(&encoding.qubo);

    let qaoa = Qaoa {
        depth,
        ..Default::default()
    };
    let res = qaoa.run(&ising, &StatevectorBackend, &mut NullObserver)?;

    // Reconstruct the best *feasible* candidate from the top basis states.
    let mut probs: Vec<(usize, f64)> = res.probabilities.iter().copied().enumerate().collect();
    probs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

    let mut best: Option<Allocation> = None;
    for (idx, _) in probs.into_iter().take(16) {
        let ext: Vec<bool> = (0..ising.n).map(|q| (idx >> q) & 1 == 1).collect();
        let selection = encoding.project(&ext);
        if problem.feasibility(&selection, TOL).feasible {
            let sel_idx: Vec<usize> = (0..n).filter(|&i| selection[i]).collect();
            let utility: f64 = sel_idx.iter().map(|&i| items[i].utility).sum();
            let memory_used: u64 = sel_idx.iter().map(|&i| items[i].mem_cost).sum();
            let cand = Allocation {
                selected: sel_idx,
                utility,
                memory_used,
                feasible: true,
            };
            if best
                .as_ref()
                .map(|b| cand.utility > b.utility)
                .unwrap_or(true)
            {
                best = Some(cand);
            }
        }
    }
    Ok(best.unwrap_or(Allocation {
        selected: vec![],
        utility: 0.0,
        memory_used: 0,
        feasible: true,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::allocation::allocate_dp;

    #[test]
    fn qaoa_converges_to_classical_optimum() {
        // Small knapsack: QAOA (native, $0) should recover the DP optimum utility.
        let items = vec![
            AllocItem {
                name: "a".into(),
                mem_cost: 2,
                utility: 3.0,
            },
            AllocItem {
                name: "b".into(),
                mem_cost: 3,
                utility: 4.0,
            },
            AllocItem {
                name: "c".into(),
                mem_cost: 1,
                utility: 1.0,
            },
        ];
        let budget = 4;
        let dp = allocate_dp(&items, budget);
        let q = allocate_qaoa(&items, budget, 3).unwrap();
        assert!(q.feasible);
        assert!(q.memory_used <= budget);
        // QAOA recovers the classical optimum utility on this instance.
        assert!(
            (q.utility - dp.utility).abs() < 1e-9,
            "qaoa utility {} vs dp optimum {}",
            q.utility,
            dp.utility
        );
    }
}
