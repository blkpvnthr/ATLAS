//! Differentiable quantum computing: exact parameter-shift gradients.
//!
//! For a gate `U(θ) = e^{-iθ P / 2}` whose generator `P` is a Pauli operator
//! (eigenvalues ±1) — i.e. `Rx`, `Ry`, `Rz`, `Rzz` in the ATLAS IR — the
//! derivative of a Hamiltonian expectation value obeys the **parameter-shift
//! rule** exactly:
//!
//! `dE/dθ = ½ [ E(θ + π/2) − E(θ − π/2) ]`.
//!
//! This module computes per-gate parameter-shift gradients and an independent
//! finite-difference gradient for verification (the two must agree to numerical
//! tolerance — see the property tests). Both are pure Rust over the exact
//! statevector; no external framework is involved.

use std::f64::consts::FRAC_PI_2;

use atlas_quantum::{Circuit, DiagonalHamiltonian, Gate};

use crate::backend::Backend;

/// Which gates carry a differentiable parameter under the parameter-shift rule.
#[must_use]
pub fn is_parametric(gate: &Gate) -> bool {
    matches!(
        gate,
        Gate::Rx { .. } | Gate::Ry { .. } | Gate::Rz { .. } | Gate::Rzz { .. }
    )
}

/// Returns the angle of each parametric gate, in circuit order.
#[must_use]
pub fn parametric_angles(circuit: &Circuit) -> Vec<f64> {
    circuit
        .gates
        .iter()
        .filter_map(|g| match *g {
            Gate::Rx { theta, .. }
            | Gate::Ry { theta, .. }
            | Gate::Rz { theta, .. }
            | Gate::Rzz { theta, .. } => Some(theta),
            _ => None,
        })
        .collect()
}

/// Returns a copy of `circuit` with a single parametric gate (the `k`-th in
/// circuit order) shifted by `delta`.
fn with_shifted_angle(circuit: &Circuit, k: usize, delta: f64) -> Circuit {
    let mut out = Circuit::new(circuit.n_qubits);
    let mut pidx = 0usize;
    for g in &circuit.gates {
        let ng = match *g {
            Gate::Rx { q, theta } => {
                let t = if pidx == k { theta + delta } else { theta };
                pidx += 1;
                Gate::Rx { q, theta: t }
            }
            Gate::Ry { q, theta } => {
                let t = if pidx == k { theta + delta } else { theta };
                pidx += 1;
                Gate::Ry { q, theta: t }
            }
            Gate::Rz { q, theta } => {
                let t = if pidx == k { theta + delta } else { theta };
                pidx += 1;
                Gate::Rz { q, theta: t }
            }
            Gate::Rzz { q0, q1, theta } => {
                let t = if pidx == k { theta + delta } else { theta };
                pidx += 1;
                Gate::Rzz { q0, q1, theta: t }
            }
            other => other,
        };
        out.gates.push(ng);
    }
    out
}

/// Evaluates `⟨H⟩` for a circuit via the backend.
fn expectation(circuit: &Circuit, ham: &DiagonalHamiltonian, backend: &dyn Backend) -> f64 {
    let state = backend.execute(circuit).expect("backend execution");
    ham.expectation(&state)
}

/// Exact parameter-shift gradient of `⟨H⟩` w.r.t. each parametric gate angle.
///
/// Returns one partial derivative per parametric gate, in circuit order.
#[must_use]
pub fn parameter_shift_gradient(
    circuit: &Circuit,
    ham: &DiagonalHamiltonian,
    backend: &dyn Backend,
) -> Vec<f64> {
    let num_params = parametric_angles(circuit).len();
    let mut grad = Vec::with_capacity(num_params);
    for k in 0..num_params {
        let plus = with_shifted_angle(circuit, k, FRAC_PI_2);
        let minus = with_shifted_angle(circuit, k, -FRAC_PI_2);
        let e_plus = expectation(&plus, ham, backend);
        let e_minus = expectation(&minus, ham, backend);
        grad.push(0.5 * (e_plus - e_minus));
    }
    grad
}

/// Central finite-difference gradient of `⟨H⟩` w.r.t. each parametric gate
/// angle. Independent of the parameter-shift rule, used to verify it.
#[must_use]
pub fn finite_difference_gradient(
    circuit: &Circuit,
    ham: &DiagonalHamiltonian,
    backend: &dyn Backend,
    eps: f64,
) -> Vec<f64> {
    let num_params = parametric_angles(circuit).len();
    let mut grad = Vec::with_capacity(num_params);
    for k in 0..num_params {
        let plus = with_shifted_angle(circuit, k, eps);
        let minus = with_shifted_angle(circuit, k, -eps);
        let e_plus = expectation(&plus, ham, backend);
        let e_minus = expectation(&minus, ham, backend);
        grad.push((e_plus - e_minus) / (2.0 * eps));
    }
    grad
}

/// Euclidean norm of a gradient vector.
#[must_use]
pub fn gradient_norm(grad: &[f64]) -> f64 {
    grad.iter().map(|g| g * g).sum::<f64>().sqrt()
}

/// Differentiation method provenance, surfaced in telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiffMethod {
    /// Exact parameter-shift rule.
    ParameterShift,
    /// Central finite differences.
    FiniteDifference,
    /// Reverse-mode adjoint (not implemented this cycle).
    Adjoint,
}

impl DiffMethod {
    /// Stable string identifier for provenance records.
    #[must_use]
    pub fn as_str(&self) -> &'static str {
        match self {
            DiffMethod::ParameterShift => "parameter_shift",
            DiffMethod::FiniteDifference => "finite_difference",
            DiffMethod::Adjoint => "adjoint",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::StatevectorBackend;
    use atlas_opt::{qubo_to_ising, Qubo};

    fn ham() -> DiagonalHamiltonian {
        // A small Ising from a QUBO.
        let mut q = Qubo::zeros(2);
        q.add_linear(0, 1.0).unwrap();
        q.add_quadratic(0, 1, -2.0).unwrap();
        DiagonalHamiltonian::from_ising(qubo_to_ising(&q))
    }

    #[test]
    fn parameter_shift_matches_finite_difference() {
        let backend = StatevectorBackend;
        let h = ham();
        let mut c = Circuit::new(2);
        c.push(Gate::H { q: 0 }).unwrap();
        c.push(Gate::H { q: 1 }).unwrap();
        c.push(Gate::Rz { q: 0, theta: 0.7 }).unwrap();
        c.push(Gate::Rzz {
            q0: 0,
            q1: 1,
            theta: 0.4,
        })
        .unwrap();
        c.push(Gate::Rx { q: 0, theta: 1.1 }).unwrap();
        c.push(Gate::Rx { q: 1, theta: 0.9 }).unwrap();

        let psr = parameter_shift_gradient(&c, &h, &backend);
        let fd = finite_difference_gradient(&c, &h, &backend, 1e-5);
        assert_eq!(psr.len(), fd.len());
        for (a, b) in psr.iter().zip(fd.iter()) {
            assert!((a - b).abs() < 1e-6, "psr {a} vs fd {b}");
        }
    }

    #[test]
    fn single_rx_gradient_matches_analytic() {
        // E(θ) = ⟨+|Rx(θ)† Z Rx(θ)|+⟩ style check on one qubit with H = Z.
        // H from Ising h0 = 1 (so H = Z0). Start |0>, apply Ry? Simpler: use Rx on |0>.
        let backend = StatevectorBackend;
        let mut q = Qubo::zeros(1);
        q.add_linear(0, 0.0).unwrap();
        let mut ising = qubo_to_ising(&q);
        ising.h[0] = 1.0; // H = Z_0
        let h = DiagonalHamiltonian::from_ising(ising);

        // Circuit: Rx(θ) on |0>. ⟨Z⟩ = cos(θ). dE/dθ = -sin(θ).
        let theta = 0.6;
        let mut c = Circuit::new(1);
        c.push(Gate::Rx { q: 0, theta }).unwrap();
        let psr = parameter_shift_gradient(&c, &h, &backend);
        assert!(
            (psr[0] - (-theta.sin())).abs() < 1e-9,
            "psr {} vs {}",
            psr[0],
            -theta.sin()
        );
    }
}
