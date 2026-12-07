//! General Pauli-string Hamiltonians `H = Σ_k c_k · P_k`.
//!
//! Unlike the diagonal Ising [`crate::DiagonalHamiltonian`], a Pauli Hamiltonian
//! may contain `X`/`Y` terms and is therefore non-diagonal — the setting VQE
//! needs. Expectation values are computed directly from the statevector (no
//! `2^n × 2^n` matrix); an exact dense matrix + Hermitian eigensolver provides
//! the independent ground-state reference for validation.

use atlas_core::Complex64;
use serde::{Deserialize, Serialize};

use crate::linalg::hermitian_eigenvalues;
use crate::statevector::StateVector;

/// A single-qubit Pauli operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Pauli {
    /// Identity.
    I,
    /// Pauli-X.
    X,
    /// Pauli-Y.
    Y,
    /// Pauli-Z.
    Z,
}

/// A weighted Pauli string, e.g. `-0.5 · X0 Z2`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PauliTerm {
    /// Real coefficient.
    pub coeff: f64,
    /// `(qubit, pauli)` factors; at most one entry per qubit. Missing qubits = I.
    pub ops: Vec<(usize, Pauli)>,
}

impl PauliTerm {
    /// Convenience constructor.
    #[must_use]
    pub fn new(coeff: f64, ops: Vec<(usize, Pauli)>) -> Self {
        Self { coeff, ops }
    }
}

/// A Hermitian Pauli-string Hamiltonian over `n` qubits.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PauliHamiltonian {
    /// Number of qubits.
    pub n: usize,
    /// Terms.
    pub terms: Vec<PauliTerm>,
}

impl PauliHamiltonian {
    /// New Hamiltonian.
    #[must_use]
    pub fn new(n: usize, terms: Vec<PauliTerm>) -> Self {
        Self { n, terms }
    }

    /// Applies one Pauli string to `amps`, returning `P|ψ⟩`. Each factor acts on
    /// a distinct qubit, so phases use the input bits of `i`.
    fn apply_term(&self, term: &PauliTerm, amps: &[Complex64]) -> Vec<Complex64> {
        let dim = amps.len();
        let i_unit = Complex64::new(0.0, 1.0);
        let mut out = vec![Complex64::new(0.0, 0.0); dim];
        for (i, &a) in amps.iter().enumerate() {
            if a == Complex64::new(0.0, 0.0) {
                continue;
            }
            let mut j = i;
            let mut phase = Complex64::new(1.0, 0.0);
            for &(q, p) in &term.ops {
                let bit = (i >> q) & 1;
                match p {
                    Pauli::I => {}
                    Pauli::X => j ^= 1 << q,
                    Pauli::Y => {
                        phase *= if bit == 0 { i_unit } else { -i_unit };
                        j ^= 1 << q;
                    }
                    Pauli::Z => {
                        if bit == 1 {
                            phase = -phase;
                        }
                    }
                }
            }
            out[j] += phase * a;
        }
        out
    }

    /// Expectation value `⟨ψ|H|ψ⟩` (real for a Hermitian `H`).
    #[must_use]
    pub fn expectation(&self, sv: &StateVector) -> f64 {
        debug_assert_eq!(sv.n, self.n);
        let mut total = 0.0;
        for term in &self.terms {
            let pv = self.apply_term(term, &sv.amps);
            // ⟨ψ|P|ψ⟩ = Σ_i conj(ψ_i) (Pψ)_i
            let mut acc = Complex64::new(0.0, 0.0);
            for (a, b) in sv.amps.iter().zip(pv.iter()) {
                acc += a.conj() * b;
            }
            total += term.coeff * acc.re;
        }
        total
    }

    /// Builds the dense `2^n × 2^n` Hermitian matrix (row-major). For small `n`.
    #[must_use]
    pub fn dense_matrix(&self) -> Vec<Complex64> {
        let dim = 1usize << self.n;
        let mut m = vec![Complex64::new(0.0, 0.0); dim * dim];
        let i_unit = Complex64::new(0.0, 1.0);
        for term in &self.terms {
            // Column i of this term: term|e_i⟩ → j with phase.
            for i in 0..dim {
                let mut j = i;
                let mut phase = Complex64::new(term.coeff, 0.0);
                for &(q, p) in &term.ops {
                    let bit = (i >> q) & 1;
                    match p {
                        Pauli::I => {}
                        Pauli::X => j ^= 1 << q,
                        Pauli::Y => {
                            phase *= if bit == 0 { i_unit } else { -i_unit };
                            j ^= 1 << q;
                        }
                        Pauli::Z => {
                            if bit == 1 {
                                phase = -phase;
                            }
                        }
                    }
                }
                m[j * dim + i] += phase;
            }
        }
        m
    }

    /// Exact ground-state energy (lowest eigenvalue) via dense diagonalization.
    #[must_use]
    pub fn ground_energy(&self) -> f64 {
        let dim = 1usize << self.n;
        let m = self.dense_matrix();
        let eig = hermitian_eigenvalues(&m, dim);
        eig.first().copied().unwrap_or(0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Circuit, Gate, StateVector};

    #[test]
    fn single_z_expectation() {
        // H = Z0. On |0>: +1. On |1>: -1.
        let h = PauliHamiltonian::new(1, vec![PauliTerm::new(1.0, vec![(0, Pauli::Z)])]);
        let zero = StateVector::zero_state(1);
        assert!((h.expectation(&zero) - 1.0).abs() < 1e-12);
        let mut c = Circuit::new(1);
        c.push(Gate::X { q: 0 }).unwrap();
        let one = StateVector::execute(&c).unwrap();
        assert!((h.expectation(&one) + 1.0).abs() < 1e-12);
    }

    #[test]
    fn x_expectation_on_plus_state() {
        // H = X0. On |+> = H|0>: ⟨X⟩ = +1.
        let h = PauliHamiltonian::new(1, vec![PauliTerm::new(1.0, vec![(0, Pauli::X)])]);
        let mut c = Circuit::new(1);
        c.push(Gate::H { q: 0 }).unwrap();
        let plus = StateVector::execute(&c).unwrap();
        assert!((h.expectation(&plus) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn transverse_field_ising_ground_energy() {
        // H = -Z0 Z1 - X0 - X1. Known ground energy for 2-qubit TFIM.
        let h = PauliHamiltonian::new(
            2,
            vec![
                PauliTerm::new(-1.0, vec![(0, Pauli::Z), (1, Pauli::Z)]),
                PauliTerm::new(-1.0, vec![(0, Pauli::X)]),
                PauliTerm::new(-1.0, vec![(1, Pauli::X)]),
            ],
        );
        // Exact lowest eigenvalue: diagonalize the 4x4. Compare to a brute
        // reference computed here via the dense matrix trace/eig consistency.
        let e0 = h.ground_energy();
        // Independent check: eigenvalues are {-√5, -1, 1, √5} (Σλ=0=tr H,
        // Σλ²=12=‖H‖²_F), so the ground energy is -√5 ≈ -2.2360679775.
        assert!((e0 - (-(5f64.sqrt()))).abs() < 1e-9, "e0={e0}");
    }

    #[test]
    fn hermitian_expectation_is_real_for_y_terms() {
        // H = Y0. On |i> = S H |0> (eigenstate of Y with +1): ⟨Y⟩ = +1.
        let h = PauliHamiltonian::new(1, vec![PauliTerm::new(1.0, vec![(0, Pauli::Y)])]);
        let mut c = Circuit::new(1);
        c.push(Gate::H { q: 0 }).unwrap();
        c.push(Gate::S { q: 0 }).unwrap();
        let yplus = StateVector::execute(&c).unwrap();
        assert!(
            (h.expectation(&yplus) - 1.0).abs() < 1e-12,
            "got {}",
            h.expectation(&yplus)
        );
    }
}
