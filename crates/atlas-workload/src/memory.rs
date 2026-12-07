//! Constrained computational memory allocation — the first ATLAS workload.
//!
//! A set of candidate memory requests (each with a memory cost and a utility)
//! must be admitted subject to a total memory budget, maximizing total utility.
//! This is a 0/1 knapsack, which encodes cleanly into a QUBO with a binary slack
//! variable for the inequality — exercising the full M1→M4 vertical.

use atlas_core::{
    AtlasError, LinearConstraint, Objective, OptimizationProblem, Relation, Result, Sense,
};
use serde::{Deserialize, Serialize};

/// A single memory request / allocation candidate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryItem {
    /// Human-readable name.
    pub name: String,
    /// Memory cost (integer units, e.g. MiB).
    pub mem_cost: i64,
    /// Utility/priority gained by admitting this item.
    pub utility: f64,
}

/// A constrained memory-allocation workload.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryAllocationWorkload {
    /// Candidate items.
    pub items: Vec<MemoryItem>,
    /// Total memory budget (integer units).
    pub budget: i64,
}

impl MemoryAllocationWorkload {
    /// Builds a small, well-posed demonstration workload.
    #[must_use]
    pub fn demo() -> Self {
        Self {
            items: vec![
                MemoryItem {
                    name: "cache-A".into(),
                    mem_cost: 3,
                    utility: 4.0,
                },
                MemoryItem {
                    name: "buffer-B".into(),
                    mem_cost: 2,
                    utility: 3.0,
                },
                MemoryItem {
                    name: "index-C".into(),
                    mem_cost: 4,
                    utility: 5.0,
                },
                MemoryItem {
                    name: "scratch-D".into(),
                    mem_cost: 1,
                    utility: 1.0,
                },
            ],
            budget: 6,
        }
    }

    /// Number of decision variables (one per item).
    #[must_use]
    pub fn num_items(&self) -> usize {
        self.items.len()
    }

    /// Constructs the unified optimization-problem contract: maximize total
    /// utility subject to the memory budget.
    ///
    /// # Errors
    /// [`AtlasError::InvalidArgument`] if there are no items, or if budget/costs
    /// are negative.
    pub fn to_problem(&self) -> Result<OptimizationProblem> {
        if self.items.is_empty() {
            return Err(AtlasError::InvalidArgument("workload has no items".into()));
        }
        if self.budget < 0 || self.items.iter().any(|i| i.mem_cost < 0) {
            return Err(AtlasError::InvalidArgument(
                "memory costs and budget must be non-negative".into(),
            ));
        }
        let n = self.items.len();
        let names: Vec<String> = self.items.iter().map(|i| i.name.clone()).collect();
        let objective = Objective {
            linear: self.items.iter().map(|i| i.utility).collect(),
            quadratic: vec![],
            constant: 0.0,
            sense: Sense::Maximize,
        };
        let constraint = LinearConstraint {
            coeffs: self.items.iter().map(|i| i.mem_cost as f64).collect(),
            relation: Relation::Le,
            rhs: self.budget as f64,
            label: "memory-budget".into(),
        };
        OptimizationProblem::new(n, names, objective, vec![constraint])
    }

    /// Total memory used by a selection of the first `num_items` variables.
    #[must_use]
    pub fn memory_used(&self, selection: &[bool]) -> i64 {
        self.items
            .iter()
            .zip(selection.iter())
            .filter(|(_, &s)| s)
            .map(|(i, _)| i.mem_cost)
            .sum()
    }

    /// Total utility of a selection.
    #[must_use]
    pub fn total_utility(&self, selection: &[bool]) -> f64 {
        self.items
            .iter()
            .zip(selection.iter())
            .filter(|(_, &s)| s)
            .map(|(i, _)| i.utility)
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn demo_problem_is_well_formed() {
        let w = MemoryAllocationWorkload::demo();
        let p = w.to_problem().unwrap();
        assert_eq!(p.num_vars, 4);
        assert_eq!(p.constraints.len(), 1);
        assert_eq!(p.constraints[0].relation, Relation::Le);
    }

    #[test]
    fn memory_and_utility_accounting() {
        let w = MemoryAllocationWorkload::demo();
        // Select cache-A(3,4) + buffer-B(2,3) => mem 5, utility 7.
        let sel = vec![true, true, false, false];
        assert_eq!(w.memory_used(&sel), 5);
        assert!((w.total_utility(&sel) - 7.0).abs() < 1e-12);
    }
}
