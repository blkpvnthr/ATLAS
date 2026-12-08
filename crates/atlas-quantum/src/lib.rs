//! # atlas-quantum
//!
//! The quantum core of ATLAS (M2):
//! - [`gate`]/[`circuit`]: a serde-serializable circuit IR.
//! - [`statevector`]: exact f64 statevector simulation with in-place kernels.
//! - [`extract`]: probabilities, amplitudes, relative phases, reduced density
//!   matrices, and von Neumann entanglement entropy.
//! - [`hamiltonian`]: diagonal Ising Hamiltonian construction + expectation.
//! - [`linalg`]: small Hermitian eigensolver backing the entropy computation.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod accel;
pub mod circuit;
pub mod extract;
pub mod gate;
pub mod hamiltonian;
pub mod linalg;
pub mod noise;
pub mod pauli;
pub mod statevector;

pub use circuit::Circuit;
pub use gate::Gate;
pub use hamiltonian::DiagonalHamiltonian;
pub use pauli::{Pauli, PauliHamiltonian, PauliTerm};
pub use statevector::StateVector;

#[cfg(test)]
mod tests {
    use super::*;
    use atlas_core::{approx_eq, Complex64, TOL, TOL_TIGHT};

    fn c(re: f64, im: f64) -> Complex64 {
        Complex64::new(re, im)
    }

    #[test]
    fn hadamard_creates_uniform_superposition() {
        let mut c0 = Circuit::new(1);
        c0.push(Gate::H { q: 0 }).unwrap();
        let sv = StateVector::execute(&c0).unwrap();
        let p = extract::probabilities(&sv);
        assert!(approx_eq(p[0], 0.5, TOL));
        assert!(approx_eq(p[1], 0.5, TOL));
        assert!(sv.is_normalized());
    }

    #[test]
    fn x_gate_flips_qubit() {
        let mut circ = Circuit::new(1);
        circ.push(Gate::X { q: 0 }).unwrap();
        let sv = StateVector::execute(&circ).unwrap();
        assert!((sv.amps[0] - c(0.0, 0.0)).norm() < TOL_TIGHT);
        assert!((sv.amps[1] - c(1.0, 0.0)).norm() < TOL_TIGHT);
    }

    #[test]
    fn little_endian_indexing_is_consistent() {
        // Set qubit 1 only: basis state should be index 2 (bit 1 set).
        let mut circ = Circuit::new(2);
        circ.push(Gate::X { q: 1 }).unwrap();
        let sv = StateVector::execute(&circ).unwrap();
        assert!(
            (sv.amps[2] - c(1.0, 0.0)).norm() < TOL_TIGHT,
            "amps={:?}",
            sv.amps
        );
    }

    #[test]
    fn bell_state_is_correct_and_maximally_entangled() {
        // H on q0, then CX(0->1) produces (|00> + |11>)/sqrt(2).
        let mut circ = Circuit::new(2);
        circ.push(Gate::H { q: 0 }).unwrap();
        circ.push(Gate::Cx {
            control: 0,
            target: 1,
        })
        .unwrap();
        let sv = StateVector::execute(&circ).unwrap();

        let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
        assert!((sv.amps[0] - c(inv_sqrt2, 0.0)).norm() < TOL);
        assert!((sv.amps[1]).norm() < TOL);
        assert!((sv.amps[2]).norm() < TOL);
        assert!((sv.amps[3] - c(inv_sqrt2, 0.0)).norm() < TOL);
        assert!(sv.is_normalized());

        // Each qubit's reduced state is maximally mixed → entropy = 1 bit.
        let s0 = extract::entanglement_entropy(&sv, &[0]);
        let s1 = extract::entanglement_entropy(&sv, &[1]);
        assert!(approx_eq(s0, 1.0, 1e-9), "S(q0)={s0}");
        assert!(approx_eq(s1, 1.0, 1e-9), "S(q1)={s1}");
    }

    #[test]
    fn product_state_has_zero_entanglement() {
        // H on both qubits → product state → zero entanglement entropy.
        let mut circ = Circuit::new(2);
        circ.push(Gate::H { q: 0 }).unwrap();
        circ.push(Gate::H { q: 1 }).unwrap();
        let sv = StateVector::execute(&circ).unwrap();
        let s = extract::entanglement_entropy(&sv, &[0]);
        assert!(approx_eq(s, 0.0, 1e-9), "expected 0, got {s}");
    }

    #[test]
    fn rz_introduces_expected_relative_phase() {
        // Prepare |+>, apply Rz(θ): amplitudes become e^{-iθ/2}|0> + e^{+iθ/2}|1>
        // scaled by 1/sqrt2. Relative phase of |1> vs |0> is θ.
        let theta = std::f64::consts::FRAC_PI_3;
        let mut circ = Circuit::new(1);
        circ.push(Gate::H { q: 0 }).unwrap();
        circ.push(Gate::Rz { q: 0, theta }).unwrap();
        let sv = StateVector::execute(&circ).unwrap();
        let rel = extract::relative_phases(&sv, 0, 1e-9);
        assert!(approx_eq(rel[1].unwrap(), theta, 1e-9), "rel={:?}", rel);
    }

    #[test]
    fn rzz_matches_cx_rz_cx_decomposition() {
        // Rzz(theta) == CX; Rz(theta) on target; CX  (on the two qubits).
        let theta = 0.731;
        let direct = {
            let mut circ = Circuit::new(2);
            circ.push(Gate::H { q: 0 }).unwrap();
            circ.push(Gate::H { q: 1 }).unwrap();
            circ.push(Gate::Rzz {
                q0: 0,
                q1: 1,
                theta,
            })
            .unwrap();
            StateVector::execute(&circ).unwrap()
        };
        let decomposed = {
            let mut circ = Circuit::new(2);
            circ.push(Gate::H { q: 0 }).unwrap();
            circ.push(Gate::H { q: 1 }).unwrap();
            circ.push(Gate::Cx {
                control: 0,
                target: 1,
            })
            .unwrap();
            circ.push(Gate::Rz { q: 1, theta }).unwrap();
            circ.push(Gate::Cx {
                control: 0,
                target: 1,
            })
            .unwrap();
            StateVector::execute(&circ).unwrap()
        };
        for (a, b) in direct.amps.iter().zip(decomposed.amps.iter()) {
            assert!((a - b).norm() < 1e-12, "{a} vs {b}");
        }
    }

    #[test]
    fn hamiltonian_expectation_on_basis_state_equals_diagonal() {
        use atlas_opt::{qubo_to_ising, Qubo};
        let mut q = Qubo::zeros(2);
        q.add_linear(0, 1.0).unwrap();
        q.add_quadratic(0, 1, -2.0).unwrap();
        let ising = qubo_to_ising(&q);
        let ham = DiagonalHamiltonian::from_ising(ising);
        // |11> basis state (index 3).
        let mut circ = Circuit::new(2);
        circ.push(Gate::X { q: 0 }).unwrap();
        circ.push(Gate::X { q: 1 }).unwrap();
        let sv = StateVector::execute(&circ).unwrap();
        let exp = ham.expectation(&sv);
        assert!(approx_eq(exp, ham.diagonal(3), 1e-12), "exp={exp}");
        // And equals the QUBO energy of x=[1,1].
        assert!(approx_eq(exp, q.energy(&[true, true]), 1e-9));
    }

    #[test]
    fn controlled_phase_acts_only_on_11() {
        // On |11>, Cp(λ) multiplies by e^{iλ}; on other basis states, identity.
        let lambda = std::f64::consts::FRAC_PI_3;
        let mut circ = Circuit::new(2);
        circ.push(Gate::X { q: 0 }).unwrap();
        circ.push(Gate::X { q: 1 }).unwrap();
        circ.push(Gate::Cp {
            control: 0,
            target: 1,
            lambda,
        })
        .unwrap();
        let sv = StateVector::execute(&circ).unwrap();
        // |11> is index 3.
        assert!((sv.amps[3] - c(lambda.cos(), lambda.sin())).norm() < TOL_TIGHT);
        // Control alone (|01>): no phase.
        let mut circ2 = Circuit::new(2);
        circ2.push(Gate::X { q: 0 }).unwrap();
        circ2
            .push(Gate::Cp {
                control: 0,
                target: 1,
                lambda,
            })
            .unwrap();
        let sv2 = StateVector::execute(&circ2).unwrap();
        assert!((sv2.amps[1] - c(1.0, 0.0)).norm() < TOL_TIGHT);
    }

    #[test]
    fn circuit_serde_round_trip() {
        let mut circ = Circuit::new(3);
        circ.push(Gate::H { q: 0 }).unwrap();
        circ.push(Gate::Rzz {
            q0: 0,
            q1: 2,
            theta: 0.5,
        })
        .unwrap();
        circ.push(Gate::Cx {
            control: 1,
            target: 2,
        })
        .unwrap();
        let s = serde_json::to_string(&circ).unwrap();
        let back: Circuit = serde_json::from_str(&s).unwrap();
        assert_eq!(circ, back);
    }
}
