//! Hamiltonian construction and expectation values.
//!
//! ATLAS problem Hamiltonians are Ising/Pauli-Z Hamiltonians
//! `H = Σ h_i Z_i + Σ J_ij Z_i Z_j + offset`, which are **diagonal** in the
//! computational basis. The diagonal entry for basis state `k` is exactly the
//! Ising energy of that bit pattern. Expectation values and ground states are
//! therefore computed without materializing a `2^n × 2^n` matrix.

use atlas_opt::Ising;

use crate::statevector::StateVector;

/// A diagonal Hamiltonian derived from an [`Ising`] model.
#[derive(Debug, Clone)]
pub struct DiagonalHamiltonian {
    ising: Ising,
}

impl DiagonalHamiltonian {
    /// Wraps an Ising model as a diagonal Hamiltonian.
    #[must_use]
    pub fn from_ising(ising: Ising) -> Self {
        Self { ising }
    }

    /// Number of qubits.
    #[must_use]
    pub fn n(&self) -> usize {
        self.ising.n
    }

    /// Diagonal entry `⟨k|H|k⟩` for basis state index `k`.
    #[must_use]
    pub fn diagonal(&self, k: usize) -> f64 {
        self.ising.energy_index(k)
    }

    /// Full diagonal (length `2^n`). Use with care for large `n`.
    #[must_use]
    pub fn diagonal_vec(&self) -> Vec<f64> {
        (0..(1usize << self.ising.n))
            .map(|k| self.ising.energy_index(k))
            .collect()
    }

    /// Expectation value `⟨ψ|H|ψ⟩ = Σ_k |amp_k|² · H_kk`.
    ///
    /// # Panics
    /// Panics (debug) if the statevector qubit count differs.
    #[must_use]
    pub fn expectation(&self, sv: &StateVector) -> f64 {
        debug_assert_eq!(sv.n, self.ising.n, "qubit count mismatch");
        sv.amps
            .iter()
            .enumerate()
            .map(|(k, a)| a.norm_sqr() * self.ising.energy_index(k))
            .sum()
    }

    /// Exact ground-state energy and the minimizing basis-state index
    /// (brute force over `2^n` diagonal entries).
    #[must_use]
    pub fn ground_state(&self) -> (f64, usize) {
        let dim = 1usize << self.ising.n;
        let mut best_e = f64::INFINITY;
        let mut best_k = 0usize;
        for k in 0..dim {
            let e = self.ising.energy_index(k);
            if e < best_e {
                best_e = e;
                best_k = k;
            }
        }
        (best_e, best_k)
    }
}
