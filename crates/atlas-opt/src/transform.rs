//! Exact QUBO ↔ Ising transformation.
//!
//! Using the substitution `x_i = (1 - s_i)/2` (ATLAS convention `s = 1 - 2x`),
//! a QUBO `f(x) = Σ a_i x_i + Σ_{i<j} b_ij x_i x_j + c` maps to an Ising model
//! with:
//!
//! - `h_i   = -a_i/2 - (1/4) Σ_{pairs containing i} b_pair`
//! - `J_ij  =  b_ij / 4`
//! - `offset = c + Σ_i a_i/2 + Σ_{i<j} b_ij/4`
//!
//! The transformation is energy-preserving: for corresponding `x` and `s`,
//! `f_QUBO(x) == E_Ising(s)` exactly (property-tested).

use crate::ising::Ising;
use crate::qubo::Qubo;

/// Converts a QUBO into its equivalent Ising model.
#[must_use]
pub fn qubo_to_ising(q: &Qubo) -> Ising {
    let n = q.n;
    let mut ising = Ising::zeros(n);
    ising.offset = q.offset;

    // Linear contributions.
    for (i, &a) in q.linear.iter().enumerate() {
        ising.h[i] += -a / 2.0;
        ising.offset += a / 2.0;
    }

    // Quadratic contributions.
    for (&(i, j), &b) in &q.quadratic {
        ising.j.insert((i, j), b / 4.0);
        ising.h[i] += -b / 4.0;
        ising.h[j] += -b / 4.0;
        ising.offset += b / 4.0;
    }

    ising
}

/// Converts an Ising model back into its equivalent QUBO.
///
/// Inverse substitution `s_i = 1 - 2x_i`:
/// - `a_i   = -2 h_i - 4 Σ_{pairs containing i} ... ` is derived directly by
///   expanding `h_i s_i` and `J_ij s_i s_j` in terms of `x`.
///
/// Concretely, with `s_i = 1 - 2x_i`:
/// - `h_i s_i = h_i - 2 h_i x_i`
/// - `J_ij s_i s_j = J_ij (1 - 2x_i)(1 - 2x_j)
///                 = J_ij - 2J_ij x_i - 2J_ij x_j + 4 J_ij x_i x_j`
#[must_use]
pub fn ising_to_qubo(ising: &Ising) -> Qubo {
    let n = ising.n;
    let mut q = Qubo::zeros(n);
    q.offset = ising.offset;

    for (i, &h) in ising.h.iter().enumerate() {
        q.linear[i] += -2.0 * h;
        q.offset += h;
    }

    for (&(i, j), &jij) in &ising.j {
        q.quadratic.insert((i, j), 4.0 * jij);
        q.linear[i] += -2.0 * jij;
        q.linear[j] += -2.0 * jij;
        q.offset += jij;
    }

    q
}
