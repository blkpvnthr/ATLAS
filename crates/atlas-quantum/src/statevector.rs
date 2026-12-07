//! Exact double-precision statevector simulation with in-place gate kernels.
//!
//! The state of `n` qubits is a `2^n` vector of [`Complex64`] amplitudes, indexed
//! in little-endian order: amplitude index `i` corresponds to the computational
//! basis state whose qubit `q` bit is `(i >> q) & 1`.
//!
//! All gate kernels mutate the amplitude buffer in place — no per-gate
//! allocation of a new `2^n` vector.

use atlas_core::{AtlasError, Complex64, Result, TOL};

use crate::circuit::Circuit;
use crate::gate::{Gate, Mat2};

/// An exact statevector.
#[derive(Debug, Clone, PartialEq)]
pub struct StateVector {
    /// Number of qubits.
    pub n: usize,
    /// `2^n` complex amplitudes (little-endian basis indexing).
    pub amps: Vec<Complex64>,
}

impl StateVector {
    /// Dimension `2^n`.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.amps.len()
    }

    /// The all-zero computational basis state `|0…0⟩`.
    #[must_use]
    pub fn zero_state(n: usize) -> Self {
        let dim = 1usize << n;
        let mut amps = vec![Complex64::new(0.0, 0.0); dim];
        amps[0] = Complex64::new(1.0, 0.0);
        Self { n, amps }
    }

    /// Builds a statevector from raw amplitudes (length must be a power of two).
    ///
    /// # Errors
    /// [`AtlasError::InvalidArgument`] if the length is not a power of two.
    pub fn from_amplitudes(amps: Vec<Complex64>) -> Result<Self> {
        let len = amps.len();
        if len == 0 || !len.is_power_of_two() {
            return Err(AtlasError::InvalidArgument(format!(
                "amplitude count {len} is not a positive power of two"
            )));
        }
        let n = len.trailing_zeros() as usize;
        Ok(Self { n, amps })
    }

    /// The squared L2 norm `Σ |amp|²` (should equal 1 for a physical state).
    #[must_use]
    pub fn norm_sqr(&self) -> f64 {
        self.amps.iter().map(|a| a.norm_sqr()).sum()
    }

    /// Returns true if the state is normalized within [`TOL`].
    #[must_use]
    pub fn is_normalized(&self) -> bool {
        (self.norm_sqr() - 1.0).abs() <= TOL
    }

    /// Applies an arbitrary single-qubit `2×2` unitary to qubit `q` in place.
    fn apply_single(&mut self, q: usize, m: &Mat2) {
        let step = 1usize << q;
        let dim = self.amps.len();
        let (u00, u01, u10, u11) = (m[0], m[1], m[2], m[3]);
        let mut i = 0;
        while i < dim {
            if i & step == 0 {
                let a = self.amps[i];
                let b = self.amps[i | step];
                self.amps[i] = u00 * a + u01 * b;
                self.amps[i | step] = u10 * a + u11 * b;
            }
            i += 1;
        }
    }

    /// In-place CNOT: flips `target` wherever `control` is set.
    fn apply_cx(&mut self, control: usize, target: usize) {
        let cstep = 1usize << control;
        let tstep = 1usize << target;
        let dim = self.amps.len();
        let mut i = 0;
        while i < dim {
            // Visit each pair once: control set, target clear.
            if (i & cstep != 0) && (i & tstep == 0) {
                self.amps.swap(i, i | tstep);
            }
            i += 1;
        }
    }

    /// In-place CZ: multiplies amplitude by -1 where both qubits are set.
    fn apply_cz(&mut self, q0: usize, q1: usize) {
        let s0 = 1usize << q0;
        let s1 = 1usize << q1;
        for (i, a) in self.amps.iter_mut().enumerate() {
            if (i & s0 != 0) && (i & s1 != 0) {
                *a = -*a;
            }
        }
    }

    /// In-place controlled phase: multiplies by `e^{i·lambda}` where both
    /// control and target bits are set.
    fn apply_cp(&mut self, control: usize, target: usize, lambda: f64) {
        let sc = 1usize << control;
        let st = 1usize << target;
        let phase = Complex64::new(lambda.cos(), lambda.sin());
        for (i, a) in self.amps.iter_mut().enumerate() {
            if (i & sc != 0) && (i & st != 0) {
                *a *= phase;
            }
        }
    }

    /// In-place ZZ rotation e^{-i θ Z⊗Z / 2}: applies a diagonal phase keyed by
    /// the parity of the two qubit bits.
    fn apply_rzz(&mut self, q0: usize, q1: usize, theta: f64) {
        let s0 = 1usize << q0;
        let s1 = 1usize << q1;
        let half = theta / 2.0;
        // Z⊗Z eigenvalue is +1 when bits agree, -1 when they differ.
        let phase_same = Complex64::new(half.cos(), -half.sin()); // e^{-i θ/2}
        let phase_diff = Complex64::new(half.cos(), half.sin()); // e^{+i θ/2}
        for (i, a) in self.amps.iter_mut().enumerate() {
            let b0 = i & s0 != 0;
            let b1 = i & s1 != 0;
            *a *= if b0 == b1 { phase_same } else { phase_diff };
        }
    }

    /// Applies a single gate in place.
    pub fn apply(&mut self, gate: &Gate) {
        if let Some((q, m)) = gate.single_qubit_matrix() {
            self.apply_single(q, &m);
            return;
        }
        match *gate {
            Gate::Cx { control, target } => self.apply_cx(control, target),
            Gate::Cz { q0, q1 } => self.apply_cz(q0, q1),
            Gate::Cp {
                control,
                target,
                lambda,
            } => self.apply_cp(control, target, lambda),
            Gate::Rzz { q0, q1, theta } => self.apply_rzz(q0, q1, theta),
            _ => unreachable!("single-qubit gate not handled by matrix path"),
        }
    }

    /// Runs an entire circuit in place.
    ///
    /// # Errors
    /// [`AtlasError::Dimension`] if the circuit's qubit count does not match.
    pub fn run(&mut self, circuit: &Circuit) -> Result<()> {
        if circuit.n_qubits != self.n {
            return Err(AtlasError::Dimension {
                context: "circuit qubits vs state qubits".into(),
                expected: self.n,
                actual: circuit.n_qubits,
            });
        }
        for g in &circuit.gates {
            self.apply(g);
        }
        Ok(())
    }

    /// Executes a circuit from the `|0…0⟩` state and returns the final state.
    ///
    /// # Errors
    /// Propagates [`StateVector::run`] errors.
    pub fn execute(circuit: &Circuit) -> Result<Self> {
        let mut sv = Self::zero_state(circuit.n_qubits);
        sv.run(circuit)?;
        Ok(sv)
    }
}
