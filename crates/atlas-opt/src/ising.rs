//! Ising model.
//!
//! `E(s) = Σ_i h[i]·s_i + Σ_{i<j} J[(i,j)]·s_i·s_j + offset`, with spins
//! `s_i ∈ {+1, -1}`.
//!
//! ATLAS convention: `s = 1 - 2x`, i.e. bit `0 ↔ s=+1`, bit `1 ↔ s=-1`, matching
//! the Pauli-Z eigenvalues `Z|0⟩=+|0⟩`, `Z|1⟩=-|1⟩`. Thus an Ising model maps
//! directly onto the diagonal Hamiltonian `H = Σ h_i Z_i + Σ J_ij Z_i Z_j`.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// An Ising model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Ising {
    /// Number of spins.
    pub n: usize,
    /// Local fields, indexed by spin.
    pub h: Vec<f64>,
    /// Couplings keyed by `(i, j)` with `i < j`.
    pub j: BTreeMap<(usize, usize), f64>,
    /// Constant energy offset.
    pub offset: f64,
}

impl Ising {
    /// Creates a zero Ising model over `n` spins.
    #[must_use]
    pub fn zeros(n: usize) -> Self {
        Self {
            n,
            h: vec![0.0; n],
            j: BTreeMap::new(),
            offset: 0.0,
        }
    }

    /// Converts a bit (`false=0`, `true=1`) to a spin (`+1`/`-1`) using
    /// `s = 1 - 2x`.
    #[inline]
    #[must_use]
    pub fn bit_to_spin(bit: bool) -> f64 {
        if bit {
            -1.0
        } else {
            1.0
        }
    }

    /// Evaluates the Ising energy from a spin vector.
    #[must_use]
    pub fn energy_spins(&self, s: &[f64]) -> f64 {
        debug_assert_eq!(s.len(), self.n);
        let mut e = self.offset;
        for (i, &hi) in self.h.iter().enumerate() {
            e += hi * s[i];
        }
        for (&(i, j), &c) in &self.j {
            e += c * s[i] * s[j];
        }
        e
    }

    /// Evaluates the Ising energy from a bit vector (applying `s = 1 - 2x`).
    #[must_use]
    pub fn energy_bits(&self, x: &[bool]) -> f64 {
        let s: Vec<f64> = x.iter().map(|&b| Self::bit_to_spin(b)).collect();
        self.energy_spins(&s)
    }

    /// Evaluates the Ising energy for the basis state with the given integer
    /// index under little-endian bit ordering (bit `q` = qubit `q`). This is the
    /// diagonal Hamiltonian entry for that computational basis state.
    #[must_use]
    pub fn energy_index(&self, index: usize) -> f64 {
        let mut e = self.offset;
        for (i, &hi) in self.h.iter().enumerate() {
            let si = if (index >> i) & 1 == 1 { -1.0 } else { 1.0 };
            e += hi * si;
        }
        for (&(i, jx), &c) in &self.j {
            let si = if (index >> i) & 1 == 1 { -1.0 } else { 1.0 };
            let sj = if (index >> jx) & 1 == 1 { -1.0 } else { 1.0 };
            e += c * si * sj;
        }
        e
    }
}
