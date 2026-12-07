//! # atlas-opt
//!
//! Optimization modeling layer for ATLAS (M1):
//! - [`Qubo`] and [`Ising`] models.
//! - The exact energy-preserving [`transform`] between them.
//! - A constraint [`encode`]r (penalty + binary slack) turning a constrained
//!   [`atlas_core::OptimizationProblem`] into an unconstrained QUBO.
//! - Independent classical reference [`solver`]s used to falsify quantum results.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod encode;
pub mod ising;
pub mod qubo;
pub mod solver;
pub mod transform;

pub use encode::{encode, EncodeConfig, Encoding};
pub use ising::Ising;
pub use qubo::Qubo;
pub use solver::{BruteForce, ClassicalSolver, SimulatedAnnealing, Solution};
pub use transform::{ising_to_qubo, qubo_to_ising};

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_qubo() -> Qubo {
        // f(x) = 2 x0 - 3 x1 + 4 x0 x1 - x1 x2 + 1.5
        let mut q = Qubo::zeros(3);
        q.add_linear(0, 2.0).unwrap();
        q.add_linear(1, -3.0).unwrap();
        q.add_quadratic(0, 1, 4.0).unwrap();
        q.add_quadratic(1, 2, -1.0).unwrap();
        q.add_offset(1.5);
        q
    }

    #[test]
    fn qubo_to_ising_preserves_energy_for_all_assignments() {
        let q = sample_qubo();
        let ising = qubo_to_ising(&q);
        for index in 0..(1usize << q.n) {
            let x: Vec<bool> = (0..q.n).map(|i| (index >> i) & 1 == 1).collect();
            let eq = q.energy(&x);
            let ei = ising.energy_bits(&x);
            let ei_idx = ising.energy_index(index);
            assert!((eq - ei).abs() < 1e-9, "x={x:?}: qubo {eq} vs ising {ei}");
            assert!(
                (eq - ei_idx).abs() < 1e-9,
                "index energy mismatch at {index}"
            );
        }
    }

    #[test]
    fn ising_to_qubo_is_inverse() {
        let q = sample_qubo();
        let ising = qubo_to_ising(&q);
        let q2 = ising_to_qubo(&ising);
        for index in 0..(1usize << q.n) {
            let x: Vec<bool> = (0..q.n).map(|i| (index >> i) & 1 == 1).collect();
            assert!((q.energy(&x) - q2.energy(&x)).abs() < 1e-9);
        }
    }

    #[test]
    fn brute_force_and_annealing_agree_on_small_instance() {
        let q = sample_qubo();
        let bf = BruteForce::default().solve(&q).unwrap();
        let sa = SimulatedAnnealing::default().solve(&q).unwrap();
        assert!(
            (bf.energy - sa.energy).abs() < 1e-9,
            "bf {} sa {}",
            bf.energy,
            sa.energy
        );
    }

    #[test]
    fn encode_equality_constraint_penalizes_violations() {
        use atlas_core::{LinearConstraint, Objective, OptimizationProblem, Relation, Sense};
        // Maximize x0 + x1 subject to x0 + x1 = 1 (exactly one selected).
        let obj = Objective {
            linear: vec![1.0, 1.0],
            quadratic: vec![],
            constant: 0.0,
            sense: Sense::Maximize,
        };
        let c = LinearConstraint {
            coeffs: vec![1.0, 1.0],
            relation: Relation::Eq,
            rhs: 1.0,
            label: "one-hot".into(),
        };
        let p = OptimizationProblem::new(2, vec![], obj, vec![c]).unwrap();
        let enc = encode(&p, &EncodeConfig::default()).unwrap();
        let sol = BruteForce::default().solve(&enc.qubo).unwrap();
        let x = enc.project(&sol.assignment);
        // Feasible optima are [true,false] or [false,true].
        assert_eq!(
            x.iter().filter(|b| **b).count(),
            1,
            "exactly one must be selected: {x:?}"
        );
        assert!(p.feasibility(&x, 1e-9).feasible);
    }

    #[test]
    fn encode_inequality_with_slack_respects_budget() {
        use atlas_core::{LinearConstraint, Objective, OptimizationProblem, Relation, Sense};
        // Maximize 3 x0 + 2 x1 + 4 x2 subject to 2 x0 + 3 x1 + 4 x2 <= 5 (knapsack).
        let obj = Objective {
            linear: vec![3.0, 2.0, 4.0],
            quadratic: vec![],
            constant: 0.0,
            sense: Sense::Maximize,
        };
        let c = LinearConstraint {
            coeffs: vec![2.0, 3.0, 4.0],
            relation: Relation::Le,
            rhs: 5.0,
            label: "budget".into(),
        };
        let p = OptimizationProblem::new(3, vec![], obj, vec![c]).unwrap();
        let enc = encode(&p, &EncodeConfig::default()).unwrap();
        let sol = BruteForce::default().solve(&enc.qubo).unwrap();
        let x = enc.project(&sol.assignment);
        assert!(
            p.feasibility(&x, 1e-9).feasible,
            "solution must respect budget: {x:?}"
        );
        // Known optimum: x0=1 (v3,w2) + x2=1 (v4,w4) = value 7, weight 6 > 5 infeasible.
        // Feasible optimum: x0=1,x1=1 -> value 5 weight 5; or x2=1 -> value4 weight4;
        // best feasible is x0=1,x1=1 (value 5). Verify value >= any single-item.
        let value: f64 = x
            .iter()
            .zip([3.0, 2.0, 4.0])
            .filter(|(b, _)| **b)
            .map(|(_, v)| v)
            .sum();
        assert!(
            value >= 5.0 - 1e-9,
            "expected value>=5, got {value} for {x:?}"
        );
    }
}
