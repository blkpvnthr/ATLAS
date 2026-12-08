//! # atlas-algorithms
//!
//! Quantum algorithm and backend execution contracts, plus a minimal validated
//! QAOA path with **differentiable** (parameter-shift) gradients.
//!
//! - [`backend`]: the [`Backend`](backend::Backend) execution contract and the
//!   exact [`StatevectorBackend`](backend::StatevectorBackend).
//! - [`gradient`]: exact parameter-shift gradients + finite-difference
//!   verification (differentiable quantum computing).
//! - [`optimizer`]: a deterministic Nelder–Mead downhill simplex.
//! - [`qaoa`]: QAOA with Nelder–Mead or gradient-descent variational loops.
//!
//! Scientific honesty: QAOA results are validated against the exact diagonal
//! ground state of the cost Hamiltonian; gradients are validated against finite
//! differences and analytic derivatives.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod backend;
pub mod durr_hoyer;
pub mod gradient;
pub mod grover;
pub mod mcx;
pub mod optimizer;
pub mod qae;
pub mod qaoa;
pub mod qft;
pub mod qkernel;
pub mod qpe;
pub mod registry;
pub mod vqe;

pub use backend::{Backend, BackendProvenance, StatevectorBackend};
pub use gradient::{
    finite_difference_gradient, gradient_norm, parameter_shift_gradient, DiffMethod,
};
pub use optimizer::{nelder_mead, OptimizeResult};
pub use qaoa::{Qaoa, QaoaObserver, QaoaResult, VariationalMethod};

#[cfg(test)]
mod tests {
    use super::*;
    use atlas_opt::{qubo_to_ising, BruteForce, ClassicalSolver, Qubo};
    use atlas_quantum::DiagonalHamiltonian;

    /// A 2-qubit ferromagnetic Ising whose ground states are |00> and |11>.
    fn ferromagnet() -> atlas_opt::Ising {
        let mut ising = atlas_opt::Ising::zeros(2);
        ising.j.insert((0, 1), -1.0); // J<0 favors aligned spins
        ising
    }

    #[test]
    fn qaoa_recovers_ground_state_nelder_mead() {
        let ising = ferromagnet();
        let backend = StatevectorBackend;
        let qaoa = Qaoa::default();
        let mut obs = qaoa::NullObserver;
        let res = qaoa.run(&ising, &backend, &mut obs).unwrap();

        let ham = DiagonalHamiltonian::from_ising(ising.clone());
        let (ground_e, _) = ham.ground_state();
        // The recovered bitstring must be a true ground state.
        assert!(
            (res.best_bitstring_energy - ground_e).abs() < 1e-6,
            "recovered energy {} vs ground {}",
            res.best_bitstring_energy,
            ground_e
        );
        // Expectation should be well below the uniform-superposition value (0).
        assert!(
            res.best_expectation < -0.5,
            "expectation {}",
            res.best_expectation
        );
    }

    #[test]
    fn qaoa_gradient_descent_also_converges() {
        let ising = ferromagnet();
        let backend = StatevectorBackend;
        let qaoa = Qaoa {
            depth: 1,
            grid_steps: 24,
            refine_iters: 0,
            method: VariationalMethod::GradientDescent {
                learning_rate: 0.1,
                steps: 60,
            },
        };
        let mut obs = qaoa::NullObserver;
        let res = qaoa.run(&ising, &backend, &mut obs).unwrap();
        let ham = DiagonalHamiltonian::from_ising(ising.clone());
        let (ground_e, _) = ham.ground_state();
        assert!(
            (res.best_bitstring_energy - ground_e).abs() < 1e-6,
            "gd recovered {} vs ground {}",
            res.best_bitstring_energy,
            ground_e
        );
        assert_eq!(res.diff_method, "parameter_shift");
        assert!(!res.grad_norm_trace.is_empty());
    }

    #[test]
    fn qaoa_parameter_gradient_matches_finite_difference() {
        let ising = ferromagnet();
        let backend = StatevectorBackend;
        let qaoa = Qaoa::default();
        let ham = DiagonalHamiltonian::from_ising(ising.clone());
        let params = vec![0.3, 0.7];

        let grad = qaoa
            .parameter_gradient(&ising, &ham, &backend, &params)
            .unwrap();

        // Independent central finite difference over the reduced (γ,β).
        let eps = 1e-5;
        let eval = |p: &[f64]| {
            let (g, b) = (p[..1].to_vec(), p[1..].to_vec());
            // Rebuild via public run path is heavy; reuse expectation through a
            // tiny helper circuit construction is internal, so finite-difference
            // the full objective by calling parameter_gradient's sibling.
            let (gammas, betas) = (g, b);
            let c = {
                // Mirror build_circuit: use the public gradient-free expectation
                // by constructing the circuit through Qaoa's builder is private;
                // instead use parameter-shift's own expectation via a fresh run.
                let mut circ = atlas_quantum::Circuit::new(ising.n);
                for q in 0..ising.n {
                    circ.push(atlas_quantum::Gate::H { q }).unwrap();
                }
                for layer in 0..gammas.len() {
                    let gamma = gammas[layer];
                    for (i, &h) in ising.h.iter().enumerate() {
                        if h != 0.0 {
                            circ.push(atlas_quantum::Gate::Rz {
                                q: i,
                                theta: 2.0 * gamma * h,
                            })
                            .unwrap();
                        }
                    }
                    for (&(i, j), &jij) in &ising.j {
                        if jij != 0.0 {
                            circ.push(atlas_quantum::Gate::Cx {
                                control: i,
                                target: j,
                            })
                            .unwrap();
                            circ.push(atlas_quantum::Gate::Rz {
                                q: j,
                                theta: 2.0 * gamma * jij,
                            })
                            .unwrap();
                            circ.push(atlas_quantum::Gate::Cx {
                                control: i,
                                target: j,
                            })
                            .unwrap();
                        }
                    }
                    let beta = betas[layer];
                    for q in 0..ising.n {
                        circ.push(atlas_quantum::Gate::Rx {
                            q,
                            theta: 2.0 * beta,
                        })
                        .unwrap();
                    }
                }
                circ
            };
            let sv = backend.execute(&c).unwrap();
            ham.expectation(&sv)
        };
        let mut fd = [0.0; 2];
        for k in 0..2 {
            let mut pp = params.clone();
            let mut pm = params.clone();
            pp[k] += eps;
            pm[k] -= eps;
            fd[k] = (eval(&pp) - eval(&pm)) / (2.0 * eps);
        }
        for (a, b) in grad.iter().zip(fd.iter()) {
            assert!((a - b).abs() < 1e-5, "psr {a} vs fd {b}");
        }
    }

    #[test]
    fn qaoa_bitstring_matches_classical_optimum() {
        // Encode a tiny QUBO, solve classically and via QAOA, compare energies.
        let mut q = Qubo::zeros(2);
        q.add_linear(0, -1.0).unwrap();
        q.add_linear(1, -1.0).unwrap();
        q.add_quadratic(0, 1, 2.0).unwrap(); // penalize both-on
        let ising = qubo_to_ising(&q);

        let classical = BruteForce::default().solve(&q).unwrap();

        let backend = StatevectorBackend;
        let res = Qaoa::default()
            .run(&ising, &backend, &mut qaoa::NullObserver)
            .unwrap();
        // QUBO energy of the QAOA bitstring.
        let qaoa_qubo_energy = q.energy(&res.best_bitstring);
        assert!(
            (qaoa_qubo_energy - classical.energy).abs() < 1e-6,
            "qaoa {} vs classical {}",
            qaoa_qubo_energy,
            classical.energy
        );
    }
}
