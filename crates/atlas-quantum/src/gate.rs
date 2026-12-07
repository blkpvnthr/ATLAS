//! Quantum gate intermediate representation.
//!
//! Gates carry their own qubit indices and parameters so a [`crate::Circuit`]
//! is a flat, serde-serializable list — exactly what the Observatory
//! `CircuitDefined` event needs. All angles are in radians.

use atlas_core::Complex64;
use serde::{Deserialize, Serialize};

const FRAC_1_SQRT_2: f64 = std::f64::consts::FRAC_1_SQRT_2;

/// A single gate operation on one or two qubits.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum Gate {
    /// Hadamard on qubit `q`.
    H {
        /// target qubit
        q: usize,
    },
    /// Pauli-X on qubit `q`.
    X {
        /// target qubit
        q: usize,
    },
    /// Pauli-Y on qubit `q`.
    Y {
        /// target qubit
        q: usize,
    },
    /// Pauli-Z on qubit `q`.
    Z {
        /// target qubit
        q: usize,
    },
    /// Phase gate S = diag(1, i).
    S {
        /// target qubit
        q: usize,
    },
    /// T gate = diag(1, e^{iπ/4}).
    T {
        /// target qubit
        q: usize,
    },
    /// Rotation about X by `theta`: e^{-i θ X / 2}.
    Rx {
        /// target qubit
        q: usize,
        /// rotation angle (radians)
        theta: f64,
    },
    /// Rotation about Y by `theta`: e^{-i θ Y / 2}.
    Ry {
        /// target qubit
        q: usize,
        /// rotation angle (radians)
        theta: f64,
    },
    /// Rotation about Z by `theta`: e^{-i θ Z / 2}.
    Rz {
        /// target qubit
        q: usize,
        /// rotation angle (radians)
        theta: f64,
    },
    /// Phase shift diag(1, e^{iλ}).
    Phase {
        /// target qubit
        q: usize,
        /// phase (radians)
        lambda: f64,
    },
    /// Controlled-X (CNOT).
    Cx {
        /// control qubit
        control: usize,
        /// target qubit
        target: usize,
    },
    /// Controlled-Z (symmetric).
    Cz {
        /// first qubit
        q0: usize,
        /// second qubit
        q1: usize,
    },
    /// Two-qubit ZZ rotation e^{-i θ Z⊗Z / 2}.
    Rzz {
        /// first qubit
        q0: usize,
        /// second qubit
        q1: usize,
        /// rotation angle (radians)
        theta: f64,
    },
    /// Controlled phase: multiplies the amplitude by `e^{i·lambda}` when both
    /// `control` and `target` are 1 (symmetric; `diag(1,1,1,e^{iλ})`). Used by
    /// the QFT and QPE.
    Cp {
        /// control qubit
        control: usize,
        /// target qubit
        target: usize,
        /// phase (radians)
        lambda: f64,
    },
}

/// A `2×2` single-qubit unitary in row-major order `[u00, u01, u10, u11]`.
pub type Mat2 = [Complex64; 4];

#[inline]
fn c(re: f64, im: f64) -> Complex64 {
    Complex64::new(re, im)
}

impl Gate {
    /// Returns the qubits this gate acts on (1 or 2 indices).
    #[must_use]
    pub fn qubits(&self) -> Vec<usize> {
        match *self {
            Gate::H { q }
            | Gate::X { q }
            | Gate::Y { q }
            | Gate::Z { q }
            | Gate::S { q }
            | Gate::T { q }
            | Gate::Rx { q, .. }
            | Gate::Ry { q, .. }
            | Gate::Rz { q, .. }
            | Gate::Phase { q, .. } => vec![q],
            Gate::Cx { control, target }
            | Gate::Cp {
                control, target, ..
            } => {
                vec![control, target]
            }
            Gate::Cz { q0, q1 } | Gate::Rzz { q0, q1, .. } => vec![q0, q1],
        }
    }

    /// For single-qubit gates, returns the `2×2` matrix and target qubit.
    /// Returns `None` for multi-qubit gates (handled by dedicated kernels).
    #[must_use]
    pub fn single_qubit_matrix(&self) -> Option<(usize, Mat2)> {
        let m = match *self {
            Gate::H { q } => (
                q,
                [
                    c(FRAC_1_SQRT_2, 0.0),
                    c(FRAC_1_SQRT_2, 0.0),
                    c(FRAC_1_SQRT_2, 0.0),
                    c(-FRAC_1_SQRT_2, 0.0),
                ],
            ),
            Gate::X { q } => (q, [c(0.0, 0.0), c(1.0, 0.0), c(1.0, 0.0), c(0.0, 0.0)]),
            Gate::Y { q } => (q, [c(0.0, 0.0), c(0.0, -1.0), c(0.0, 1.0), c(0.0, 0.0)]),
            Gate::Z { q } => (q, [c(1.0, 0.0), c(0.0, 0.0), c(0.0, 0.0), c(-1.0, 0.0)]),
            Gate::S { q } => (q, [c(1.0, 0.0), c(0.0, 0.0), c(0.0, 0.0), c(0.0, 1.0)]),
            Gate::T { q } => {
                let p = std::f64::consts::FRAC_PI_4;
                (
                    q,
                    [c(1.0, 0.0), c(0.0, 0.0), c(0.0, 0.0), c(p.cos(), p.sin())],
                )
            }
            Gate::Rx { q, theta } => {
                let (ch, sh) = ((theta / 2.0).cos(), (theta / 2.0).sin());
                (q, [c(ch, 0.0), c(0.0, -sh), c(0.0, -sh), c(ch, 0.0)])
            }
            Gate::Ry { q, theta } => {
                let (ch, sh) = ((theta / 2.0).cos(), (theta / 2.0).sin());
                (q, [c(ch, 0.0), c(-sh, 0.0), c(sh, 0.0), c(ch, 0.0)])
            }
            Gate::Rz { q, theta } => {
                let half = theta / 2.0;
                (
                    q,
                    [
                        c(half.cos(), -half.sin()),
                        c(0.0, 0.0),
                        c(0.0, 0.0),
                        c(half.cos(), half.sin()),
                    ],
                )
            }
            Gate::Phase { q, lambda } => (
                q,
                [
                    c(1.0, 0.0),
                    c(0.0, 0.0),
                    c(0.0, 0.0),
                    c(lambda.cos(), lambda.sin()),
                ],
            ),
            _ => return None,
        };
        Some(m)
    }
}
