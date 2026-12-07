//! Variational Quantum Eigensolver (M4.7).
//!
//! Minimizes `⟨ψ(θ)|H|ψ(θ)⟩` over a hardware-efficient ansatz (layers of `Ry`
//! rotations + a CX entangling ring) to estimate the ground-state energy of a
//! general [`PauliHamiltonian`]. The classical outer loop is the deterministic
//! Nelder–Mead optimizer. Validated against exact dense diagonalization.

use atlas_quantum::{Circuit, Gate, PauliHamiltonian, StateVector};

use crate::optimizer::nelder_mead;

/// VQE configuration.
#[derive(Debug, Clone)]
pub struct Vqe {
    /// Number of ansatz layers (each: Ry on every qubit + CX ring).
    pub layers: usize,
    /// Nelder–Mead iterations.
    pub max_iters: usize,
    /// Number of deterministic restarts from distinct initial points.
    pub restarts: usize,
}

impl Default for Vqe {
    fn default() -> Self {
        Self {
            layers: 2,
            max_iters: 600,
            restarts: 4,
        }
    }
}

/// VQE result.
#[derive(Debug, Clone)]
pub struct VqeResult {
    /// Best variational energy found.
    pub energy: f64,
    /// Exact ground energy (independent reference).
    pub exact_ground: f64,
    /// Absolute error `|energy − exact_ground|`.
    pub error: f64,
    /// Optimized parameters.
    pub params: Vec<f64>,
    /// Energy per outer evaluation (convergence trace).
    pub convergence: Vec<f64>,
}

impl Vqe {
    /// Parameter count: one `Ry` angle per qubit per (layer+1) rotation block.
    fn num_params(&self, n: usize) -> usize {
        n * (self.layers + 1)
    }

    /// Builds the hardware-efficient ansatz circuit for `params`.
    #[must_use]
    pub fn ansatz(&self, n: usize, params: &[f64]) -> Circuit {
        let mut c = Circuit::new(n);
        let mut idx = 0;
        // Initial rotation block.
        for q in 0..n {
            c.push(Gate::Ry {
                q,
                theta: params[idx],
            })
            .expect("valid");
            idx += 1;
        }
        for _ in 0..self.layers {
            // Entangling ring.
            for q in 0..n {
                let t = (q + 1) % n;
                if q != t {
                    c.push(Gate::Cx {
                        control: q,
                        target: t,
                    })
                    .expect("valid");
                }
            }
            // Rotation block.
            for q in 0..n {
                c.push(Gate::Ry {
                    q,
                    theta: params[idx],
                })
                .expect("valid");
                idx += 1;
            }
        }
        c
    }

    /// Energy of a parameter vector.
    fn energy(&self, h: &PauliHamiltonian, params: &[f64]) -> f64 {
        let circuit = self.ansatz(h.n, params);
        let sv = StateVector::execute(&circuit).expect("run ansatz");
        h.expectation(&sv)
    }

    /// Runs VQE on `h`.
    #[must_use]
    pub fn run(&self, h: &PauliHamiltonian) -> VqeResult {
        let np = self.num_params(h.n);
        let exact_ground = h.ground_energy();
        let mut convergence: Vec<f64> = Vec::new();
        let mut best: Option<(f64, Vec<f64>)> = None;

        for r in 0..self.restarts.max(1) {
            // Deterministic distinct start points (no RNG → reproducible).
            let start: Vec<f64> = (0..np)
                .map(|i| {
                    let s = (r as f64 + 1.0) * 0.618;
                    0.3 + 0.37 * ((i as f64 + 1.0) * s).sin()
                })
                .collect();
            let mut traced = |p: &[f64]| {
                let e = self.energy(h, p);
                convergence.push(e);
                e
            };
            let res = nelder_mead(&mut traced, &start, 0.4, self.max_iters, 1e-12);
            if best.as_ref().map(|(e, _)| res.value < *e).unwrap_or(true) {
                best = Some((res.value, res.x));
            }
        }

        let (energy, params) = best.expect("at least one restart");
        VqeResult {
            error: (energy - exact_ground).abs(),
            energy,
            exact_ground,
            params,
            convergence,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use atlas_quantum::{Pauli, PauliTerm};

    #[test]
    fn vqe_finds_tfim_ground_energy() {
        // 2-qubit transverse-field Ising: ground energy -√5.
        let h = PauliHamiltonian::new(
            2,
            vec![
                PauliTerm::new(-1.0, vec![(0, Pauli::Z), (1, Pauli::Z)]),
                PauliTerm::new(-1.0, vec![(0, Pauli::X)]),
                PauliTerm::new(-1.0, vec![(1, Pauli::X)]),
            ],
        );
        let res = Vqe::default().run(&h);
        assert!((res.exact_ground - (-(5f64.sqrt()))).abs() < 1e-9);
        assert!(
            res.error < 1e-3,
            "VQE energy {} vs exact {} (err {})",
            res.energy,
            res.exact_ground,
            res.error
        );
    }

    #[test]
    fn vqe_finds_single_qubit_ground_energy() {
        // H = Z + X on one qubit: eigenvalues ±√2 → ground -√2.
        let h = PauliHamiltonian::new(
            1,
            vec![
                PauliTerm::new(1.0, vec![(0, Pauli::Z)]),
                PauliTerm::new(1.0, vec![(0, Pauli::X)]),
            ],
        );
        let res = Vqe {
            layers: 1,
            ..Default::default()
        }
        .run(&h);
        assert!((res.exact_ground - (-(2f64.sqrt()))).abs() < 1e-9);
        assert!(res.error < 1e-4, "err {}", res.error);
    }

    #[test]
    fn vqe_energy_is_variational_upper_bound() {
        // VQE energy must never dip below the exact ground energy.
        let h = PauliHamiltonian::new(
            2,
            vec![
                PauliTerm::new(0.5, vec![(0, Pauli::Z)]),
                PauliTerm::new(-1.0, vec![(0, Pauli::X), (1, Pauli::X)]),
                PauliTerm::new(0.3, vec![(1, Pauli::Z)]),
            ],
        );
        let res = Vqe::default().run(&h);
        assert!(
            res.energy >= res.exact_ground - 1e-9,
            "variational bound violated"
        );
    }
}
