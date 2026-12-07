//! Quantum Phase Estimation (M4.4).
//!
//! Estimates the eigenphase `φ` of a unitary `U` on an eigenstate `|ψ⟩`,
//! `U|ψ⟩ = e^{2πiφ}|ψ⟩`. This implementation uses the canonical model unitary
//! `U = diag(1, e^{2πiφ})` acting on one target qubit, whose `|1⟩` eigenstate
//! has eigenphase `φ`. Controlled-`U^{2^k}` is the exact controlled phase
//! `Cp(2π·φ·2^k)`. The phase register (qubits `0..t`) is Fourier-inverted to read
//! out `φ ≈ m/2^t`.
//!
//! Qubits `0..t` are the counting/phase register (qubit 0 = LSB); qubit `t` is
//! the eigenstate target.

use std::f64::consts::PI;

use atlas_quantum::{Circuit, Gate, StateVector};

use crate::qft::inverse_qft_circuit;

/// Builds the QPE circuit for the model unitary with eigenphase `phi`, using a
/// `t`-qubit phase register.
#[must_use]
pub fn qpe_circuit(t: usize, phi: f64) -> Circuit {
    let n = t + 1;
    let target = t;
    let mut c = Circuit::new(n);
    // Phase register into uniform superposition.
    for k in 0..t {
        c.push(Gate::H { q: k }).expect("valid");
    }
    // Prepare the |1⟩ eigenstate on the target.
    c.push(Gate::X { q: target }).expect("valid");
    // Controlled-U^{2^k}: phase 2π·φ·2^k when control k and target are set.
    for k in 0..t {
        let lambda = 2.0 * PI * phi * (1u64 << k) as f64;
        c.push(Gate::Cp {
            control: k,
            target,
            lambda,
        })
        .expect("valid");
    }
    // Inverse QFT on the phase register (gates reference only qubits 0..t-1).
    for g in inverse_qft_circuit(t).gates {
        c.push(g).expect("valid");
    }
    c
}

/// Result of phase estimation.
#[derive(Debug, Clone)]
pub struct PhaseEstimate {
    /// Phase-register size.
    pub t: usize,
    /// Most probable measured integer `m`.
    pub measured: usize,
    /// Estimated phase `m / 2^t`.
    pub phi_estimate: f64,
    /// Probability of the most probable outcome.
    pub probability: f64,
    /// Marginal probabilities over the phase register (length `2^t`).
    pub distribution: Vec<f64>,
}

/// Runs QPE and returns the estimate (native statevector).
#[must_use]
pub fn estimate_phase(t: usize, phi: f64) -> PhaseEstimate {
    let circuit = qpe_circuit(t, phi);
    let sv = StateVector::execute(&circuit).expect("run qpe");
    marginal_estimate(t, &sv)
}

/// Marginalizes a QPE statevector over the target qubit to read the phase
/// register.
#[must_use]
pub fn marginal_estimate(t: usize, sv: &StateVector) -> PhaseEstimate {
    let dim_reg = 1usize << t;
    let target_bit = 1usize << t;
    let mut distribution = vec![0.0; dim_reg];
    for m in 0..dim_reg {
        // Sum over target bit (0 and 1); the eigenstate keeps target = 1.
        let p0 = sv.amps[m].norm_sqr();
        let p1 = sv.amps[m | target_bit].norm_sqr();
        distribution[m] = p0 + p1;
    }
    let (measured, &probability) = distribution
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .unwrap();
    PhaseEstimate {
        t,
        measured,
        phi_estimate: measured as f64 / dim_reg as f64,
        probability,
        distribution,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_dyadic_phases_are_recovered_with_certainty() {
        // φ = m0 / 2^t is exactly representable → QPE returns m0 w.p. 1.
        let t = 4;
        for m0 in 0..(1usize << t) {
            let phi = m0 as f64 / (1usize << t) as f64;
            let est = estimate_phase(t, phi);
            assert_eq!(est.measured, m0, "phi={phi}");
            assert!((est.phi_estimate - phi).abs() < 1e-12);
            assert!(est.probability > 1.0 - 1e-9, "p={}", est.probability);
        }
    }

    #[test]
    fn non_dyadic_phase_is_closely_estimated() {
        // φ = 0.3 with t=6 → best estimate within one LSB (1/64 ≈ 0.0156).
        let t = 6;
        let phi = 0.3;
        let est = estimate_phase(t, phi);
        assert!(
            (est.phi_estimate - phi).abs() <= 1.0 / (1usize << t) as f64 + 1e-9,
            "est={} phi={}",
            est.phi_estimate,
            phi
        );
        // Dominant outcome should carry substantial probability.
        assert!(est.probability > 0.3, "p={}", est.probability);
    }
}
