//! Property-based tests for the quantum core.
//!
//! Central invariants:
//! - Gate application preserves the statevector norm (unitarity).
//! - Probabilities are non-negative and sum to 1.
//! - Entanglement entropy of a subsystem equals that of its complement (purity
//!   of the global state).

use atlas_quantum::{extract, Circuit, Gate, StateVector};
use proptest::prelude::*;

fn arb_gate(n: usize) -> impl Strategy<Value = Gate> {
    let q = 0..n;
    let q2 = 0..n;
    prop_oneof![
        q.clone().prop_map(|q| Gate::H { q }),
        q.clone().prop_map(|q| Gate::X { q }),
        q.clone().prop_map(|q| Gate::Y { q }),
        q.clone().prop_map(|q| Gate::Z { q }),
        (q.clone(), -3.1f64..3.1).prop_map(|(q, theta)| Gate::Rx { q, theta }),
        (q.clone(), -3.1f64..3.1).prop_map(|(q, theta)| Gate::Ry { q, theta }),
        (q.clone(), -3.1f64..3.1).prop_map(|(q, theta)| Gate::Rz { q, theta }),
        (q.clone(), q2.clone())
            .prop_filter("distinct", |(a, b)| a != b)
            .prop_map(|(control, target)| Gate::Cx { control, target }),
        (q.clone(), q2.clone(), -3.1f64..3.1)
            .prop_filter("distinct", |(a, b, _)| a != b)
            .prop_map(|(q0, q1, theta)| Gate::Rzz { q0, q1, theta }),
    ]
}

prop_compose! {
    fn arb_circuit(n: usize, max_gates: usize)(
        gates in prop::collection::vec(arb_gate(n), 0..max_gates)
    ) -> Circuit {
        let mut c = Circuit::new(n);
        for g in gates {
            c.push(g).unwrap();
        }
        c
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(300))]

    #[test]
    fn simulation_preserves_norm(circ in arb_circuit(4, 30)) {
        let sv = StateVector::execute(&circ).unwrap();
        prop_assert!((sv.norm_sqr() - 1.0).abs() < 1e-9, "norm^2 = {}", sv.norm_sqr());
    }

    #[test]
    fn probabilities_form_distribution(circ in arb_circuit(4, 30)) {
        let sv = StateVector::execute(&circ).unwrap();
        let p = extract::probabilities(&sv);
        for &pi in &p {
            prop_assert!(pi >= -1e-12);
        }
        let sum: f64 = p.iter().sum();
        prop_assert!((sum - 1.0).abs() < 1e-9, "sum = {sum}");
    }

    #[test]
    fn bipartition_entropy_symmetry(circ in arb_circuit(4, 30)) {
        let sv = StateVector::execute(&circ).unwrap();
        // For a pure global state, S(A) == S(complement of A).
        let s_a = extract::entanglement_entropy(&sv, &[0, 1]);
        let s_b = extract::entanglement_entropy(&sv, &[2, 3]);
        prop_assert!((s_a - s_b).abs() < 1e-7, "S(A)={s_a} S(B)={s_b}");
    }
}
