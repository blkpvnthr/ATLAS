//! # atlas-core
//!
//! Foundation crate for the ATLAS quantum-first scientific computing engine.
//!
//! It provides:
//! - [`numeric`]: the canonical [`Complex64`] alias and tolerance helpers.
//! - [`error`]: the unified [`AtlasError`] type.
//! - [`problem`]: the unified mathematical optimization-problem contract
//!   ([`OptimizationProblem`]) that every ATLAS workload speaks.
//!
//! Conventions (authoritative — see `docs/ARCHITECTURE.md`):
//! - Qubit indexing is little-endian: qubit `q` is bit `q` of a basis index.
//! - Spin/bit/QUBO relation: `s = 1 − 2x`, so QUBO variable `x_i` equals the
//!   measured bit of qubit `i`.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod error;
pub mod numeric;
pub mod problem;

pub use error::{AtlasError, Result};
pub use numeric::{approx_eq, approx_eq_c, Complex64, TOL, TOL_TIGHT};
pub use problem::{
    ConstraintViolation, FeasibilityReport, LinearConstraint, Objective, OptimizationProblem,
    Relation, Sense,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn objective_evaluates_linear_and_quadratic() {
        let obj = Objective {
            linear: vec![1.0, -2.0, 3.0],
            quadratic: vec![((0, 1), 5.0), ((1, 2), -1.0)],
            constant: 0.5,
            sense: Sense::Minimize,
        };
        // x = [1, 1, 0]: linear 1 + (-2) + 0 = -1; quad (0,1)=5, (1,2)=0; +0.5
        let v = obj.evaluate(&[true, true, false]);
        assert!(approx_eq(v, -1.0 + 5.0 + 0.5, TOL), "got {v}");
    }

    #[test]
    fn constraint_violation_semantics() {
        let le = LinearConstraint {
            coeffs: vec![2.0, 3.0],
            relation: Relation::Le,
            rhs: 4.0,
            label: "budget".into(),
        };
        assert_eq!(le.violation(&[true, false]), 0.0); // lhs 2 <= 4
        assert_eq!(le.violation(&[true, true]), 1.0); // lhs 5 > 4, overshoot 1

        let eq = LinearConstraint {
            coeffs: vec![1.0, 1.0],
            relation: Relation::Eq,
            rhs: 1.0,
            label: "pick-one".into(),
        };
        assert_eq!(eq.violation(&[true, false]), 0.0);
        assert_eq!(eq.violation(&[true, true]), 1.0);
        assert_eq!(eq.violation(&[false, false]), 1.0);
    }

    #[test]
    fn problem_validates_dimensions() {
        let obj = Objective {
            linear: vec![1.0, 2.0],
            quadratic: vec![],
            constant: 0.0,
            sense: Sense::Minimize,
        };
        let bad = OptimizationProblem::new(3, vec![], obj.clone(), vec![]);
        assert!(matches!(bad, Err(AtlasError::Dimension { .. })));

        let good = OptimizationProblem::new(2, vec![], obj, vec![]).unwrap();
        assert_eq!(good.num_vars, 2);
    }

    #[test]
    fn feasibility_report_collects_violations() {
        let obj = Objective {
            linear: vec![0.0, 0.0],
            quadratic: vec![],
            constant: 0.0,
            sense: Sense::Minimize,
        };
        let c = LinearConstraint {
            coeffs: vec![1.0, 1.0],
            relation: Relation::Le,
            rhs: 1.0,
            label: "cap".into(),
        };
        let p = OptimizationProblem::new(2, vec![], obj, vec![c]).unwrap();
        let r = p.feasibility(&[true, true], TOL);
        assert!(!r.feasible);
        assert_eq!(r.violations.len(), 1);
        assert_eq!(r.violations[0].label, "cap");
    }

    #[test]
    fn problem_round_trips_through_json() {
        let obj = Objective {
            linear: vec![1.0, 2.0],
            quadratic: vec![((0, 1), -3.0)],
            constant: 1.0,
            sense: Sense::Maximize,
        };
        let p = OptimizationProblem::new(2, vec!["a".into(), "b".into()], obj, vec![]).unwrap();
        let s = serde_json::to_string(&p).unwrap();
        let back: OptimizationProblem = serde_json::from_str(&s).unwrap();
        assert_eq!(p, back);
    }
}
