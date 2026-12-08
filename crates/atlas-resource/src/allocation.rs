//! M6.3 — Memory allocation optimization (constrained 0/1 knapsack).
//!
//! Classical reference: exact dynamic programming + greedy. The equivalent QUBO
//! formulation and QAOA execution path are provided by `atlas-workload`
//! (constrained memory allocation); here we focus on the classical optimizers
//! used to validate any quantum recommendation. Recommendation mode only.

use serde::{Deserialize, Serialize};

/// A memory allocation candidate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AllocItem {
    /// Name.
    pub name: String,
    /// Integer memory cost (units).
    pub mem_cost: u64,
    /// Utility gained if allocated.
    pub utility: f64,
}

/// An allocation result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Allocation {
    /// Selected item indices.
    pub selected: Vec<usize>,
    /// Total utility.
    pub utility: f64,
    /// Total memory used.
    pub memory_used: u64,
    /// Whether within budget.
    pub feasible: bool,
}

/// Exact 0/1 knapsack via dynamic programming (optimal). `budget` must be a
/// modest integer (DP table is `n × budget`).
#[must_use]
pub fn allocate_dp(items: &[AllocItem], budget: u64) -> Allocation {
    let n = items.len();
    let b = budget as usize;
    // dp[w] = best utility achievable with capacity w.
    let mut dp = vec![0.0f64; b + 1];
    let mut keep = vec![vec![false; b + 1]; n];
    for (i, it) in items.iter().enumerate() {
        let c = it.mem_cost as usize;
        for w in (c..=b).rev() {
            let cand = dp[w - c] + it.utility;
            if cand > dp[w] {
                dp[w] = cand;
                keep[i][w] = true;
            }
        }
    }
    // Backtrack.
    let mut w = b;
    let mut selected = Vec::new();
    for i in (0..n).rev() {
        if w >= items[i].mem_cost as usize && keep[i][w] {
            selected.push(i);
            w -= items[i].mem_cost as usize;
        }
    }
    selected.reverse();
    let memory_used: u64 = selected.iter().map(|&i| items[i].mem_cost).sum();
    Allocation {
        utility: selected.iter().map(|&i| items[i].utility).sum(),
        memory_used,
        feasible: memory_used <= budget,
        selected,
    }
}

/// Greedy allocation by descending utility/cost ratio.
#[must_use]
pub fn allocate_greedy(items: &[AllocItem], budget: u64) -> Allocation {
    let mut order: Vec<usize> = (0..items.len()).collect();
    order.sort_by(|&a, &b| {
        let ra = items[a].utility / items[a].mem_cost.max(1) as f64;
        let rb = items[b].utility / items[b].mem_cost.max(1) as f64;
        rb.partial_cmp(&ra).unwrap()
    });
    let mut used = 0u64;
    let mut selected = Vec::new();
    for i in order {
        if used + items[i].mem_cost <= budget {
            used += items[i].mem_cost;
            selected.push(i);
        }
    }
    selected.sort_unstable();
    Allocation {
        utility: selected.iter().map(|&i| items[i].utility).sum(),
        memory_used: used,
        feasible: used <= budget,
        selected,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn items() -> Vec<AllocItem> {
        vec![
            AllocItem {
                name: "a".into(),
                mem_cost: 3,
                utility: 4.0,
            },
            AllocItem {
                name: "b".into(),
                mem_cost: 2,
                utility: 3.0,
            },
            AllocItem {
                name: "c".into(),
                mem_cost: 4,
                utility: 5.0,
            },
            AllocItem {
                name: "d".into(),
                mem_cost: 1,
                utility: 1.0,
            },
        ]
    }

    #[test]
    fn dp_is_optimal_vs_bruteforce() {
        let it = items();
        let budget = 6;
        let dp = allocate_dp(&it, budget);
        // Brute-force optimum.
        let n = it.len();
        let mut best = 0.0f64;
        for mask in 0..(1u32 << n) {
            let sel: Vec<usize> = (0..n).filter(|&i| (mask >> i) & 1 == 1).collect();
            let m: u64 = sel.iter().map(|&i| it[i].mem_cost).sum();
            if m <= budget {
                best = best.max(sel.iter().map(|&i| it[i].utility).sum::<f64>());
            }
        }
        assert!(
            (dp.utility - best).abs() < 1e-9,
            "dp {} vs brute {}",
            dp.utility,
            best
        );
        assert!(dp.feasible);
    }

    #[test]
    fn greedy_is_feasible_and_no_better_than_dp() {
        let it = items();
        let dp = allocate_dp(&it, 6);
        let gr = allocate_greedy(&it, 6);
        assert!(gr.feasible);
        assert!(
            gr.utility <= dp.utility + 1e-9,
            "greedy {} > dp {}",
            gr.utility,
            dp.utility
        );
    }
}
