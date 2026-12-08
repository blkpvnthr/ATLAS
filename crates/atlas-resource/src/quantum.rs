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
use crate::placement::{place_exhaustive, PlacedDataset, Placement, StorageTier};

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

/// Solves storage placement via a QUBO → QAOA (native, $0): one binary per
/// (dataset, tier) with a one-hot assignment constraint and per-tier capacity
/// constraints, minimizing `Σ access_freq·latency + size·cost`. Validated by the
/// caller against the exhaustive optimum.
///
/// # Errors
/// Propagates problem-construction / encoding / QAOA errors.
pub fn place_qaoa(
    datasets: &[PlacedDataset],
    tiers: &[StorageTier],
    depth: usize,
) -> atlas_core::Result<Placement> {
    let nd = datasets.len();
    let nt = tiers.len();
    let nvar = nd * nt;
    let idx = |d: usize, t: usize| d * nt + t;

    // Linear objective: cost of placing dataset d on tier t.
    let mut linear = vec![0.0; nvar];
    for d in 0..nd {
        for t in 0..nt {
            linear[idx(d, t)] = datasets[d].access_freq * tiers[t].latency_ms
                + datasets[d].size as f64 * tiers[t].cost_per_byte;
        }
    }
    let objective = Objective {
        linear,
        quadratic: vec![],
        constant: 0.0,
        sense: Sense::Minimize,
    };

    // One-hot: each dataset on exactly one tier.
    let mut constraints = Vec::new();
    for d in 0..nd {
        let mut coeffs = vec![0.0; nvar];
        for t in 0..nt {
            coeffs[idx(d, t)] = 1.0;
        }
        constraints.push(LinearConstraint {
            coeffs,
            relation: Relation::Eq,
            rhs: 1.0,
            label: format!("one-hot-{d}"),
        });
    }
    // Capacity: Σ_d size_d x_{d,t} ≤ cap_t.
    for t in 0..nt {
        let mut coeffs = vec![0.0; nvar];
        for d in 0..nd {
            coeffs[idx(d, t)] = datasets[d].size as f64;
        }
        constraints.push(LinearConstraint {
            coeffs,
            relation: Relation::Le,
            rhs: tiers[t].capacity as f64,
            label: format!("cap-{t}"),
        });
    }

    let problem = OptimizationProblem::new(nvar, vec![], objective, constraints)?;
    let encoding = encode(&problem, &EncodeConfig::default())?;
    let ising = qubo_to_ising(&encoding.qubo);
    let qaoa = Qaoa {
        depth,
        ..Default::default()
    };
    let res = qaoa.run(&ising, &StatevectorBackend, &mut NullObserver)?;

    // Reconstruct: among the most-probable feasible basis states, pick the one
    // with the lowest true placement cost (standard QAOA post-processing —
    // sample, filter feasible, select the best by the real objective).
    let mut probs: Vec<(usize, f64)> = res.probabilities.iter().copied().enumerate().collect();
    probs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    let mut best: Option<Placement> = None;
    for (basis, _) in probs.into_iter().take(64) {
        let ext: Vec<bool> = (0..ising.n).map(|q| (basis >> q) & 1 == 1).collect();
        let sel = encoding.project(&ext);
        if !problem.feasibility(&sel, TOL).feasible {
            continue;
        }
        let mut assignment = vec![None; nd];
        for d in 0..nd {
            for t in 0..nt {
                if sel[idx(d, t)] {
                    assignment[d] = Some(t);
                }
            }
        }
        let mut used = vec![0u64; nt];
        let mut cost = 0.0;
        for (d, a) in assignment.iter().enumerate() {
            if let Some(t) = a {
                used[*t] += datasets[d].size;
                cost += datasets[d].access_freq * tiers[*t].latency_ms
                    + datasets[d].size as f64 * tiers[*t].cost_per_byte;
            }
        }
        let feasible = assignment.iter().all(|a| a.is_some())
            && used.iter().zip(tiers).all(|(u, t)| *u <= t.capacity);
        if feasible && best.as_ref().map(|b| cost < b.cost).unwrap_or(true) {
            best = Some(Placement {
                assignment,
                cost,
                feasible,
            });
        }
    }
    let _ = place_exhaustive; // referenced for the validation caller
    Ok(best.unwrap_or(Placement {
        assignment: vec![None; nd],
        cost: f64::INFINITY,
        feasible: false,
    }))
}

#[cfg(test)]
mod placement_tests {
    use super::*;
    use crate::placement::{place_exhaustive, PlacedDataset, StorageTier};

    #[test]
    fn placement_qaoa_matches_exhaustive_optimum() {
        let datasets = vec![
            PlacedDataset {
                name: "hot".into(),
                size: 1,
                access_freq: 100.0,
            },
            PlacedDataset {
                name: "cold".into(),
                size: 1,
                access_freq: 1.0,
            },
        ];
        let tiers = vec![
            StorageTier {
                name: "ssd".into(),
                capacity: 1,
                latency_ms: 0.1,
                cost_per_byte: 1.0,
            },
            StorageTier {
                name: "hdd".into(),
                capacity: 2,
                latency_ms: 5.0,
                cost_per_byte: 0.1,
            },
        ];
        let opt = place_exhaustive(&datasets, &tiers);
        let q = place_qaoa(&datasets, &tiers, 3).unwrap();
        assert!(q.feasible, "QAOA placement must be feasible");
        // QAOA recovers the exhaustive optimum cost on this small instance.
        assert!(
            (q.cost - opt.cost).abs() < 1e-6,
            "qaoa {} vs opt {}",
            q.cost,
            opt.cost
        );
    }
}

/// Solves task→machine scheduling via a QUBO → QAOA (native, $0): one binary
/// per (task, machine), one-hot assignment, minimizing the load-balancing
/// objective `Σ_m (Σ_t dur_t x_{t,m})²` (which drives makespan down). Returns
/// `(assignment, makespan)`. Validated by the caller against exhaustive minimum
/// makespan.
///
/// # Errors
/// Propagates problem/encoding/QAOA errors.
pub fn schedule_qaoa(
    durations: &[f64],
    machines: usize,
    depth: usize,
) -> atlas_core::Result<(Vec<usize>, f64)> {
    let nt = durations.len();
    let nm = machines;
    let nvar = nt * nm;
    let idx = |t: usize, m: usize| t * nm + m;

    // Objective: Σ_m (Σ_t dur_t x_{t,m})². Diagonal dur² folds into linear
    // (x²=x); off-diagonal pairs contribute 2·dur_t·dur_t'.
    let mut linear = vec![0.0; nvar];
    let mut quadratic = Vec::new();
    for m in 0..nm {
        for t in 0..nt {
            linear[idx(t, m)] += durations[t] * durations[t];
            for t2 in (t + 1)..nt {
                quadratic.push(((idx(t, m), idx(t2, m)), 2.0 * durations[t] * durations[t2]));
            }
        }
    }
    let objective = Objective {
        linear,
        quadratic,
        constant: 0.0,
        sense: Sense::Minimize,
    };

    // One-hot: each task on exactly one machine.
    let mut constraints = Vec::new();
    for t in 0..nt {
        let mut coeffs = vec![0.0; nvar];
        for m in 0..nm {
            coeffs[idx(t, m)] = 1.0;
        }
        constraints.push(LinearConstraint {
            coeffs,
            relation: Relation::Eq,
            rhs: 1.0,
            label: format!("task-{t}-onehot"),
        });
    }

    let problem = OptimizationProblem::new(nvar, vec![], objective, constraints)?;
    let encoding = encode(&problem, &EncodeConfig::default())?;
    let ising = qubo_to_ising(&encoding.qubo);
    let qaoa = Qaoa {
        depth,
        ..Default::default()
    };
    let res = qaoa.run(&ising, &StatevectorBackend, &mut NullObserver)?;

    let makespan = |assign: &[usize]| -> f64 {
        let mut load = vec![0.0; nm];
        for (t, &m) in assign.iter().enumerate() {
            load[m] += durations[t];
        }
        load.into_iter().fold(0.0, f64::max)
    };

    // Reconstruct the min-makespan feasible assignment from top basis states.
    let mut probs: Vec<(usize, f64)> = res.probabilities.iter().copied().enumerate().collect();
    probs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    let mut best: Option<(Vec<usize>, f64)> = None;
    for (basis, _) in probs.into_iter().take(64) {
        let ext: Vec<bool> = (0..ising.n).map(|q| (basis >> q) & 1 == 1).collect();
        let sel = encoding.project(&ext);
        if !problem.feasibility(&sel, TOL).feasible {
            continue;
        }
        let mut assign = vec![0usize; nt];
        for t in 0..nt {
            for m in 0..nm {
                if sel[idx(t, m)] {
                    assign[t] = m;
                }
            }
        }
        let ms = makespan(&assign);
        if best.as_ref().map(|b| ms < b.1).unwrap_or(true) {
            best = Some((assign, ms));
        }
    }
    Ok(best.unwrap_or((vec![0; nt], f64::INFINITY)))
}

#[cfg(test)]
mod scheduling_tests {
    use super::*;

    fn exhaustive_min_makespan(durations: &[f64], nm: usize) -> f64 {
        let nt = durations.len();
        let total = (nm as u64).pow(nt as u32);
        let mut best = f64::INFINITY;
        for code in 0..total {
            let mut c = code;
            let mut load = vec![0.0; nm];
            for &d in durations {
                load[(c % nm as u64) as usize] += d;
                c /= nm as u64;
            }
            best = best.min(load.into_iter().fold(0.0, f64::max));
        }
        best
    }

    #[test]
    fn scheduling_qaoa_matches_optimal_makespan() {
        let durations = vec![3.0, 2.0, 2.0];
        let nm = 2;
        let opt = exhaustive_min_makespan(&durations, nm); // = 4.0
        let (assign, ms) = schedule_qaoa(&durations, nm, 3).unwrap();
        assert_eq!(assign.len(), 3);
        assert!(
            (ms - opt).abs() < 1e-9,
            "qaoa makespan {ms} vs optimal {opt}"
        );
    }
}
