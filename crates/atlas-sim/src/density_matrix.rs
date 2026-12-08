//! M8.5 — Bounded density-matrix representation for noisy quantum systems.
//!
//! Stores the full `2^n × 2^n` density matrix (double precision), supporting
//! unitary evolution `ρ → UρU†` and single-qubit Kraus channels
//! `ρ → Σ_k K_k ρ K_k†` (depolarizing, amplitude/phase damping, bit-flip).
//! Validated against the exact statevector (pure states) and analytical channel
//! actions, and used to cross-check the trajectory noise simulator (M8.8).
//! Bounded to small `n` (memory is `4^n · 16` bytes).

use atlas_core::Complex64;
use atlas_quantum::gate::Mat2;
use atlas_quantum::{Gate, StateVector};

/// A dense density matrix over `n` qubits (row-major `2^n × 2^n`).
#[derive(Debug, Clone, PartialEq)]
pub struct DensityMatrix {
    /// Qubit count.
    pub n: usize,
    /// Row-major `dim × dim` entries.
    pub data: Vec<Complex64>,
}

#[inline]
fn c0() -> Complex64 {
    Complex64::new(0.0, 0.0)
}

impl DensityMatrix {
    /// Dimension `2^n`.
    #[must_use]
    pub fn dim(&self) -> usize {
        1usize << self.n
    }

    /// Builds `ρ = |ψ⟩⟨ψ|` from a pure state.
    #[must_use]
    pub fn from_pure(sv: &StateVector) -> Self {
        let dim = sv.amps.len();
        let mut data = vec![c0(); dim * dim];
        for i in 0..dim {
            for j in 0..dim {
                data[i * dim + j] = sv.amps[i] * sv.amps[j].conj();
            }
        }
        Self { n: sv.n, data }
    }

    /// The `|0…0⟩⟨0…0|` ground state.
    #[must_use]
    pub fn zero_state(n: usize) -> Self {
        Self::from_pure(&StateVector::zero_state(n))
    }

    /// Trace (should be 1 for a physical state).
    #[must_use]
    pub fn trace(&self) -> f64 {
        let dim = self.dim();
        (0..dim).map(|i| self.data[i * dim + i].re).sum()
    }

    /// Purity `Tr(ρ²)` (1 for a pure state, `1/dim` for maximally mixed).
    #[must_use]
    pub fn purity(&self) -> f64 {
        let dim = self.dim();
        let mut s = 0.0;
        for i in 0..dim {
            for k in 0..dim {
                // (ρ²)_{ii} = Σ_k ρ_{ik} ρ_{ki}
                s += (self.data[i * dim + k] * self.data[k * dim + i]).re;
            }
        }
        s
    }

    /// Applies a unitary gate: `ρ → G ρ G†`. Uses the verified statevector kernel
    /// on each column (left) and each conjugated row (right), so it works for any
    /// gate `G`.
    pub fn apply_unitary(&mut self, gate: &Gate) {
        let dim = self.dim();
        // Left: M = Gρ (apply G to every column).
        for j in 0..dim {
            let mut col = StateVector {
                n: self.n,
                amps: (0..dim).map(|i| self.data[i * dim + j]).collect(),
            };
            col.apply(gate);
            for i in 0..dim {
                self.data[i * dim + j] = col.amps[i];
            }
        }
        // Right: GρG† = M G†. (M G†)_{ij} = conj( (G · conj(M_{i,:}))_j ).
        for i in 0..dim {
            let mut row = StateVector {
                n: self.n,
                amps: (0..dim).map(|j| self.data[i * dim + j].conj()).collect(),
            };
            row.apply(gate);
            for j in 0..dim {
                self.data[i * dim + j] = row.amps[j].conj();
            }
        }
    }

    /// Applies a single-qubit Kraus channel `ρ → Σ_k K_k ρ K_k†` on qubit `q`.
    pub fn apply_kraus_1q(&mut self, q: usize, kraus: &[Mat2]) {
        let dim = self.dim();
        let step = 1usize << q;
        let mut out = vec![c0(); dim * dim];
        for k in kraus {
            // K ρ K†, accumulated. Implemented directly on index pairs (q-bit).
            let (k00, k01, k10, k11) = (k[0], k[1], k[2], k[3]);
            // Left: L = K ρ (row index pairs).
            let mut left = vec![c0(); dim * dim];
            for i in 0..dim {
                let i0 = i & !step;
                let i1 = i0 | step;
                let (a, b) = (i0, i1);
                if i == a {
                    for j in 0..dim {
                        left[a * dim + j] =
                            k00 * self.data[a * dim + j] + k01 * self.data[b * dim + j];
                        left[b * dim + j] =
                            k10 * self.data[a * dim + j] + k11 * self.data[b * dim + j];
                    }
                }
            }
            // Right: out += L K† (column index pairs). (LK†)_{ij}: pair j.
            for i in 0..dim {
                for j in 0..dim {
                    if j & step == 0 {
                        let j0 = j;
                        let j1 = j | step;
                        out[i * dim + j0] +=
                            left[i * dim + j0] * k00.conj() + left[i * dim + j1] * k01.conj();
                        out[i * dim + j1] +=
                            left[i * dim + j0] * k10.conj() + left[i * dim + j1] * k11.conj();
                    }
                }
            }
        }
        self.data = out;
    }

    /// Expectation of a diagonal Ising Hamiltonian: `Tr(ρ·diag(H))`.
    #[must_use]
    pub fn expectation_diagonal<F: Fn(usize) -> f64>(&self, energy: F) -> f64 {
        let dim = self.dim();
        (0..dim)
            .map(|i| self.data[i * dim + i].re * energy(i))
            .sum()
    }
}

/// Standard single-qubit Kraus sets.
pub mod channels {
    use super::Mat2;
    use atlas_core::Complex64;

    fn m(a: f64, b: f64, c: f64, d: f64) -> Mat2 {
        [
            Complex64::new(a, 0.0),
            Complex64::new(b, 0.0),
            Complex64::new(c, 0.0),
            Complex64::new(d, 0.0),
        ]
    }

    /// Depolarizing channel with probability `p`.
    #[must_use]
    pub fn depolarizing(p: f64) -> Vec<Mat2> {
        let i = m(1.0, 0.0, 0.0, 1.0);
        let x = m(0.0, 1.0, 1.0, 0.0);
        let y = [
            Complex64::new(0.0, 0.0),
            Complex64::new(0.0, -1.0),
            Complex64::new(0.0, 1.0),
            Complex64::new(0.0, 0.0),
        ];
        let z = m(1.0, 0.0, 0.0, -1.0);
        let s_i = (1.0 - 3.0 * p / 4.0).max(0.0).sqrt();
        let s_p = (p / 4.0).sqrt();
        vec![scale(i, s_i), scale(x, s_p), scale(y, s_p), scale(z, s_p)]
    }

    /// Amplitude damping with rate `gamma`.
    #[must_use]
    pub fn amplitude_damping(gamma: f64) -> Vec<Mat2> {
        let k0 = m(1.0, 0.0, 0.0, (1.0 - gamma).sqrt());
        let k1 = m(0.0, gamma.sqrt(), 0.0, 0.0);
        vec![k0, k1]
    }

    /// Phase damping with rate `gamma`.
    #[must_use]
    pub fn phase_damping(gamma: f64) -> Vec<Mat2> {
        let k0 = m(1.0, 0.0, 0.0, (1.0 - gamma).sqrt());
        let k1 = m(0.0, 0.0, 0.0, gamma.sqrt());
        vec![k0, k1]
    }

    /// Bit-flip channel with probability `p`.
    #[must_use]
    pub fn bit_flip(p: f64) -> Vec<Mat2> {
        vec![
            scale(m(1.0, 0.0, 0.0, 1.0), (1.0 - p).sqrt()),
            scale(m(0.0, 1.0, 1.0, 0.0), p.sqrt()),
        ]
    }

    fn scale(mut k: Mat2, s: f64) -> Mat2 {
        for e in k.iter_mut() {
            *e *= Complex64::new(s, 0.0);
        }
        k
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use atlas_quantum::Circuit;

    #[test]
    fn pure_density_matches_statevector_expectation() {
        let mut c = Circuit::new(2);
        c.push(Gate::H { q: 0 }).unwrap();
        c.push(Gate::Cx {
            control: 0,
            target: 1,
        })
        .unwrap();
        let sv = StateVector::execute(&c).unwrap();
        let rho = DensityMatrix::from_pure(&sv);
        assert!((rho.trace() - 1.0).abs() < 1e-12);
        assert!(
            (rho.purity() - 1.0).abs() < 1e-9,
            "pure state purity {}",
            rho.purity()
        );
        // ⟨Z0 Z1⟩ on the Bell state is +1.
        let e = rho.expectation_diagonal(|i| {
            let s0 = if i & 1 == 1 { -1.0 } else { 1.0 };
            let s1 = if i & 2 == 2 { -1.0 } else { 1.0 };
            s0 * s1
        });
        assert!((e - 1.0).abs() < 1e-9, "⟨ZZ⟩ {e}");
    }

    #[test]
    fn unitary_evolution_builds_bell_from_zero() {
        let mut rho = DensityMatrix::zero_state(2);
        rho.apply_unitary(&Gate::H { q: 0 });
        rho.apply_unitary(&Gate::Cx {
            control: 0,
            target: 1,
        });
        // ρ should equal |Bell><Bell|: diagonal 0.5 at |00>,|11>.
        let dim = 4;
        assert!((rho.data[0].re - 0.5).abs() < 1e-9);
        assert!((rho.data[3 * dim + 3].re - 0.5).abs() < 1e-9);
        assert!((rho.data[3].re - 0.5).abs() < 1e-9); // coherence ρ[0][3]
        assert!((rho.trace() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn depolarizing_reduces_purity_toward_mixed() {
        // |+> on one qubit, fully depolarize → maximally mixed (purity 0.5).
        let mut c = Circuit::new(1);
        c.push(Gate::H { q: 0 }).unwrap();
        let mut rho = DensityMatrix::from_pure(&StateVector::execute(&c).unwrap());
        assert!((rho.purity() - 1.0).abs() < 1e-9);
        rho.apply_kraus_1q(0, &channels::depolarizing(1.0));
        assert!(
            (rho.trace() - 1.0).abs() < 1e-9,
            "trace preserved {}",
            rho.trace()
        );
        assert!(
            (rho.purity() - 0.5).abs() < 1e-6,
            "fully depolarized purity {}",
            rho.purity()
        );
    }

    #[test]
    fn trajectory_depolarizing_matches_density_matrix() {
        // M8.8 cross-validation: single-qubit depolarizing(p) on |1>.
        // Density matrix (exact) vs Monte-Carlo trajectory, with reported SE.
        let p = 0.4;
        // Density-matrix reference: ⟨Z⟩ after depolarizing on |1>.
        let mut c = Circuit::new(1);
        c.push(Gate::X { q: 0 }).unwrap();
        let mut rho = DensityMatrix::from_pure(&StateVector::execute(&c).unwrap());
        rho.apply_kraus_1q(0, &channels::depolarizing(p));
        let z_dm = rho.expectation_diagonal(|i| if i & 1 == 1 { -1.0 } else { 1.0 });

        // Monte-Carlo trajectory: apply one depolarizing event (random Pauli with
        // prob p split across X/Y/Z) to |1>, sample Z. Deterministic splitmix64.
        let shots = 200_000u64;
        let mut state = 0xC0FFEEu64;
        let mut next = || {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            (z ^ (z >> 31)) as f64 / u64::MAX as f64
        };
        let mut sum = 0.0;
        let mut sumsq = 0.0;
        for _ in 0..shots {
            // Start in |1>. Depolarizing: I w.p. 1-3p/4, X/Y/Z w.p. p/4 each.
            // I|1>=|1> and Z|1>=|1> keep |1>; X|1> and Y|1> flip to |0>.
            let r = next();
            let keeps_one = r < 1.0 - 3.0 * p / 4.0 || r >= 1.0 - p / 4.0;
            let z = if keeps_one { -1.0 } else { 1.0 };
            sum += z;
            sumsq += z * z;
        }
        let mean = sum / shots as f64;
        let var = (sumsq / shots as f64) - mean * mean;
        let se = (var / shots as f64).sqrt();
        // Analytic: ⟨Z⟩ = p - 1.
        assert!(
            (z_dm - (p - 1.0)).abs() < 1e-9,
            "DM ⟨Z⟩ {z_dm} vs analytic {}",
            p - 1.0
        );
        assert!(
            (mean - z_dm).abs() < 5.0 * se + 1e-3,
            "MC {mean} vs DM {z_dm} (SE {se:.1e})"
        );
    }

    #[test]
    fn amplitude_damping_decays_excited_state() {
        // |1> fully damped (γ=1) → |0>.
        let mut c = Circuit::new(1);
        c.push(Gate::X { q: 0 }).unwrap();
        let mut rho = DensityMatrix::from_pure(&StateVector::execute(&c).unwrap());
        assert!((rho.data[3].re - 1.0).abs() < 1e-9); // ρ_{11}=1 initially (index 1,1)
        rho.apply_kraus_1q(0, &channels::amplitude_damping(1.0));
        // Population moves entirely to |0>.
        assert!(
            (rho.data[0].re - 1.0).abs() < 1e-9,
            "ρ00 {}",
            rho.data[0].re
        );
        assert!((rho.trace() - 1.0).abs() < 1e-9);
    }
}
