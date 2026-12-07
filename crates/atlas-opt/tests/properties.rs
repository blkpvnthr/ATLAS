//! Property-based tests for the optimization layer.
//!
//! The central invariant: the QUBO ↔ Ising transformation is exactly
//! energy-preserving for every assignment, for arbitrary random models.

use atlas_opt::{ising_to_qubo, qubo_to_ising, Qubo};
use proptest::prelude::*;

prop_compose! {
    fn arb_qubo(max_n: usize)(
        n in 1usize..=max_n,
    )(
        linear in prop::collection::vec(-5.0f64..5.0, n),
        quad in prop::collection::vec((0usize..n, 0usize..n, -5.0f64..5.0), 0..(n * n)),
        offset in -5.0f64..5.0,
        n in Just(n),
    ) -> Qubo {
        let mut q = Qubo::zeros(n);
        for (i, v) in linear.into_iter().enumerate() {
            q.add_linear(i, v).unwrap();
        }
        for (i, j, v) in quad {
            if i != j {
                q.add_quadratic(i, j, v).unwrap();
            }
        }
        q.add_offset(offset);
        q
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(400))]

    #[test]
    fn qubo_ising_energy_equivalence(q in arb_qubo(8)) {
        let ising = qubo_to_ising(&q);
        for index in 0..(1usize << q.n) {
            let x: Vec<bool> = (0..q.n).map(|i| (index >> i) & 1 == 1).collect();
            let eq = q.energy(&x);
            let ei = ising.energy_bits(&x);
            let ei_idx = ising.energy_index(index);
            prop_assert!((eq - ei).abs() < 1e-9, "qubo {} vs ising {}", eq, ei);
            prop_assert!((eq - ei_idx).abs() < 1e-9, "qubo {} vs ising_index {}", eq, ei_idx);
        }
    }

    #[test]
    fn ising_to_qubo_round_trip(q in arb_qubo(7)) {
        let ising = qubo_to_ising(&q);
        let q2 = ising_to_qubo(&ising);
        for index in 0..(1usize << q.n) {
            let x: Vec<bool> = (0..q.n).map(|i| (index >> i) & 1 == 1).collect();
            prop_assert!((q.energy(&x) - q2.energy(&x)).abs() < 1e-9);
        }
    }
}
