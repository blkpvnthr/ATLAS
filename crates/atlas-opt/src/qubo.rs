//! Quadratic Unconstrained Binary Optimization (QUBO) model.
//!
//! `minimize  f(x) = Σ_i linear[i]·x_i + Σ_{i<j} quadratic[(i,j)]·x_i·x_j + offset`
//! over `x ∈ {0,1}^n`.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

use atlas_core::{AtlasError, Result};

/// A QUBO model. Quadratic terms are stored with a strict `i < j` key; diagonal
/// contributions live in `linear` (because `x_i^2 = x_i` for binary `x`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Qubo {
    /// Number of binary variables.
    pub n: usize,
    /// Linear coefficients, indexed by variable.
    pub linear: Vec<f64>,
    /// Off-diagonal quadratic coefficients keyed by `(i, j)` with `i < j`.
    pub quadratic: BTreeMap<(usize, usize), f64>,
    /// Constant energy offset.
    pub offset: f64,
}

impl Qubo {
    /// Creates a zero QUBO over `n` variables.
    #[must_use]
    pub fn zeros(n: usize) -> Self {
        Self {
            n,
            linear: vec![0.0; n],
            quadratic: BTreeMap::new(),
            offset: 0.0,
        }
    }

    /// Adds `v` to the linear coefficient of variable `i`.
    ///
    /// # Errors
    /// [`AtlasError::IndexOutOfRange`] if `i >= n`.
    pub fn add_linear(&mut self, i: usize, v: f64) -> Result<()> {
        if i >= self.n {
            return Err(AtlasError::IndexOutOfRange {
                index: i,
                num: self.n,
            });
        }
        self.linear[i] += v;
        Ok(())
    }

    /// Adds `v` to the quadratic coefficient of the pair `(i, j)`. A diagonal
    /// term `i == j` is folded into `linear[i]`; off-diagonal terms are stored
    /// under the ordered key `(min, max)`.
    ///
    /// # Errors
    /// [`AtlasError::IndexOutOfRange`] if either index is `>= n`.
    pub fn add_quadratic(&mut self, i: usize, j: usize, v: f64) -> Result<()> {
        if i >= self.n {
            return Err(AtlasError::IndexOutOfRange {
                index: i,
                num: self.n,
            });
        }
        if j >= self.n {
            return Err(AtlasError::IndexOutOfRange {
                index: j,
                num: self.n,
            });
        }
        if i == j {
            self.linear[i] += v;
        } else {
            let key = (i.min(j), i.max(j));
            *self.quadratic.entry(key).or_insert(0.0) += v;
        }
        Ok(())
    }

    /// Adds `v` to the constant offset.
    pub fn add_offset(&mut self, v: f64) {
        self.offset += v;
    }

    /// Evaluates the QUBO energy for a binary assignment.
    ///
    /// # Panics
    /// Panics (debug) if `x.len() != n`.
    #[must_use]
    pub fn energy(&self, x: &[bool]) -> f64 {
        debug_assert_eq!(x.len(), self.n, "assignment length mismatch");
        let mut e = self.offset;
        for (i, &li) in self.linear.iter().enumerate() {
            if x[i] {
                e += li;
            }
        }
        for (&(i, j), &c) in &self.quadratic {
            if x[i] && x[j] {
                e += c;
            }
        }
        e
    }
}
