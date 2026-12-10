//! Minimal, scientifically validated QAOA execution path.
//!
//! Given an Ising cost Hamiltonian `H_C = Σ h_i Z_i + Σ J_ij Z_i Z_j (+ offset)`,
//! QAOA prepares `|+⟩^⊗n`, applies `p` alternating cost/mixer layers, and
//! classically optimizes the angles `(γ, β)` to minimize `⟨H_C⟩`.
//!
//! The cost layer is built from **real gates** that exercise the kernels:
//! `RZ(2γh_i)` per qubit and `RZZ` realized as `CX · RZ(2γJ_ij) · CX` per
//! coupling. The mixer is `RX(2β)` per qubit. The outer optimizer is the
//! deterministic Nelder–Mead in [`crate::optimizer`], seeded (for `p = 1`) by a
//! coarse grid search — so the entire run is reproducible.
//!
//! Correctness is established by comparison against the exact diagonal ground
//! state of `H_C`.

use atlas_core::{AtlasError, Result};
use atlas_opt::Ising;
use atlas_quantum::{Circuit, DiagonalHamiltonian, Gate, StateVector};

use crate::backend::Backend;
use crate::gradient::{parameter_shift_gradient, DiffMethod};
use crate::optimizer::nelder_mead;

/// The classical outer-loop method used to optimize the variational angles.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum VariationalMethod {
    /// Deterministic derivative-free Nelder–Mead.
    NelderMead,
    /// Gradient descent using exact parameter-shift gradients.
    GradientDescent {
        /// Learning rate.
        learning_rate: f64,
        /// Number of gradient steps.
        steps: usize,
    },
}

/// Observer hook for streaming QAOA progress and intermediate states. All
/// methods default to no-ops so pure/unit usage needs no observer. The workload
/// implements this to bridge into Observatory events.
#[allow(unused_variables)]
pub trait QaoaObserver {
    /// Called once with the problem size when the run starts.
    fn on_start(&mut self, n_qubits: usize, depth: usize) {}
    /// Called with the compiled circuit for the final parameters.
    fn on_circuit(&mut self, circuit: &Circuit) {}
    /// Called each outer iteration with the current parameter vector.
    fn on_parameters(&mut self, iteration: usize, params: &[f64]) {}
    /// Called each outer iteration with the best objective so far.
    fn on_convergence(&mut self, iteration: usize, best_value: f64) {}
    /// Called during the final trace with an intermediate state after a layer.
    /// `layer == 0` is the initial superposition; `layer == k` is after the
    /// k-th cost+mixer layer.
    fn on_intermediate_state(&mut self, layer: usize, state: &StateVector) {}
}

/// A no-op observer.
pub struct NullObserver;
impl QaoaObserver for NullObserver {}

/// QAOA configuration.
#[derive(Debug, Clone)]
pub struct Qaoa {
    /// Circuit depth `p` (number of cost+mixer layers).
    pub depth: usize,
    /// Grid resolution per angle for the `p = 1` seed search.
    pub grid_steps: usize,
    /// Maximum Nelder–Mead iterations.
    pub refine_iters: usize,
    /// Classical outer-loop optimization method.
    pub method: VariationalMethod,
}

impl Default for Qaoa {
    fn default() -> Self {
        Self {
            depth: 1,
            grid_steps: 24,
            refine_iters: 400,
            method: VariationalMethod::NelderMead,
        }
    }
}

/// QAOA result.
#[derive(Debug, Clone)]
pub struct QaoaResult {
    /// Best angles `[γ_0..γ_{p-1}, β_0..β_{p-1}]`.
    pub best_params: Vec<f64>,
    /// Minimized expectation `⟨H_C⟩` (includes the Ising offset).
    pub best_expectation: f64,
    /// Final statevector at the best parameters.
    pub final_state: StateVector,
    /// Basis-state probabilities of the final state.
    pub probabilities: Vec<f64>,
    /// Most probable basis state as a little-endian bit vector.
    pub best_bitstring: Vec<bool>,
    /// Ising/QUBO energy of `best_bitstring`.
    pub best_bitstring_energy: f64,
    /// Expectation value recorded per outer iteration (convergence trace).
    pub convergence: Vec<f64>,
    /// Gradient L2 norm per outer iteration (empty for derivative-free methods).
    pub grad_norm_trace: Vec<f64>,
    /// Differentiation method used (provenance).
    pub diff_method: &'static str,
}

impl Qaoa {
    /// Builds the QAOA circuit for the given angles.
    fn build_circuit(ising: &Ising, gammas: &[f64], betas: &[f64]) -> Circuit {
        let n = ising.n;
        let mut c = Circuit::new(n);
        // Initial uniform superposition.
        for q in 0..n {
            c.push(Gate::H { q }).expect("valid qubit");
        }
        for layer in 0..gammas.len() {
            let gamma = gammas[layer];
            // Cost unitary: local fields.
            for (i, &h) in ising.h.iter().enumerate() {
                if h != 0.0 {
                    c.push(Gate::Rz {
                        q: i,
                        theta: 2.0 * gamma * h,
                    })
                    .expect("valid qubit");
                }
            }
            // Cost unitary: couplings via CX · RZ · CX (exercises two-qubit kernels).
            for (&(i, j), &jij) in &ising.j {
                if jij != 0.0 {
                    c.push(Gate::Cx {
                        control: i,
                        target: j,
                    })
                    .expect("valid");
                    c.push(Gate::Rz {
                        q: j,
                        theta: 2.0 * gamma * jij,
                    })
                    .expect("valid");
                    c.push(Gate::Cx {
                        control: i,
                        target: j,
                    })
                    .expect("valid");
                }
            }
            // Mixer.
            let beta = betas[layer];
            for q in 0..n {
                c.push(Gate::Rx {
                    q,
                    theta: 2.0 * beta,
                })
                .expect("valid qubit");
            }
        }
        c
    }

    /// Builds the canonical parameterized QAOA circuit for the given angle
    /// vector `[γ_0..γ_{p-1}, β_0..β_{p-1}]`. This is the single canonical
    /// circuit executed across all backends.
    #[must_use]
    pub fn ansatz_circuit(&self, ising: &Ising, params: &[f64]) -> Circuit {
        let (gammas, betas) = Self::split_params(params, self.depth);
        Self::build_circuit(ising, &gammas, &betas)
    }

    fn split_params(params: &[f64], depth: usize) -> (Vec<f64>, Vec<f64>) {
        let gammas = params[..depth].to_vec();
        let betas = params[depth..].to_vec();
        (gammas, betas)
    }

    /// Evaluates `⟨H_C⟩` for a parameter vector.
    fn expectation(
        &self,
        ising: &Ising,
        ham: &DiagonalHamiltonian,
        backend: &dyn Backend,
        params: &[f64],
    ) -> Result<(f64, StateVector)> {
        let (gammas, betas) = Self::split_params(params, self.depth);
        let circuit = Self::build_circuit(ising, &gammas, &betas);
        let state = backend.execute(&circuit)?;
        let value = ham.expectation(&state);
        Ok((value, state))
    }

    /// Runs QAOA against a backend, streaming progress to `observer`.
    ///
    /// # Errors
    /// Propagates backend errors; returns [`AtlasError::InvalidArgument`] for a
    /// zero-qubit or zero-depth problem.
    pub fn run<O: QaoaObserver>(
        &self,
        ising: &Ising,
        backend: &dyn Backend,
        observer: &mut O,
    ) -> Result<QaoaResult> {
        if ising.n == 0 {
            return Err(AtlasError::InvalidArgument(
                "QAOA requires >= 1 qubit".into(),
            ));
        }
        if self.depth == 0 {
            return Err(AtlasError::InvalidArgument(
                "QAOA depth must be >= 1".into(),
            ));
        }
        let ham = DiagonalHamiltonian::from_ising(ising.clone());
        observer.on_start(ising.n, self.depth);

        let mut convergence: Vec<f64> = Vec::new();
        let mut iter_counter = 0usize;

        // --- Seed the optimizer ---
        let seed_params = self.seed_params(ising, &ham, backend)?;

        // --- Refine ---
        let mut grad_norm_trace: Vec<f64> = Vec::new();
        let (best_x, diff_method) = match self.method {
            VariationalMethod::NelderMead => {
                let mut best_seen = f64::INFINITY;
                let objective = |params: &[f64]| -> f64 {
                    // Backend execution is deterministic; errors map to +inf so
                    // the optimizer avoids invalid regions.
                    match self.expectation(ising, &ham, backend, params) {
                        Ok((v, _)) => v,
                        Err(_) => f64::INFINITY,
                    }
                };
                let mut traced = |params: &[f64]| {
                    let v = objective(params);
                    if v < best_seen {
                        best_seen = v;
                    }
                    observer.on_parameters(iter_counter, params);
                    observer.on_convergence(iter_counter, best_seen);
                    convergence.push(best_seen);
                    iter_counter += 1;
                    v
                };
                let step = std::f64::consts::PI / 8.0;
                let opt = nelder_mead(&mut traced, &seed_params, step, self.refine_iters, 1e-10);
                (opt.x, "derivative_free_nelder_mead")
            }
            VariationalMethod::GradientDescent {
                learning_rate,
                steps,
            } => {
                let mut params = seed_params.clone();
                // Track the best-seen iterate. Fixed-step gradient descent on the
                // non-convex QAOA energy landscape is NOT monotone: with a bounded
                // step budget the last iterate frequently overshoots the minimum
                // and can be worse than an earlier iterate (and even worse than the
                // seed). Returning the argmin of ⟨H_C⟩ over all evaluated iterates
                // is standard optimizer hygiene — it strictly dominates returning
                // the final iterate, is deterministic, and matches the Nelder–Mead
                // branch (which returns its best simplex vertex). The per-iteration
                // dynamics, convergence trace, and gradient-norm trace are
                // unchanged; only the RETURNED point changes.
                // See docs/observatory/QAOA_GRADIENT_QUALIFICATION.md.
                let mut best_x = params.clone();
                let mut best_val = f64::INFINITY;
                for _ in 0..steps {
                    let (value, _) = self.expectation(ising, &ham, backend, &params)?;
                    let grad = self.parameter_gradient(ising, &ham, backend, &params)?;
                    let gnorm = crate::gradient::gradient_norm(&grad);
                    observer.on_parameters(iter_counter, &params);
                    observer.on_convergence(iter_counter, value);
                    convergence.push(value);
                    grad_norm_trace.push(gnorm);
                    if value < best_val {
                        best_val = value;
                        best_x = params.clone();
                    }
                    iter_counter += 1;
                    if gnorm < 1e-8 {
                        break;
                    }
                    for (p, g) in params.iter_mut().zip(grad.iter()) {
                        *p -= learning_rate * g;
                    }
                }
                (best_x, DiffMethod::ParameterShift.as_str())
            }
        };

        // --- Final state at the optimum ---
        let (best_expectation, final_state) = self.expectation(ising, &ham, backend, &best_x)?;

        // Emit the final circuit and a layer-by-layer intermediate-state trace.
        let (gammas, betas) = Self::split_params(&best_x, self.depth);
        let final_circuit = Self::build_circuit(ising, &gammas, &betas);
        observer.on_circuit(&final_circuit);
        self.emit_intermediate_trace(ising, &best_x, observer);

        // --- Reconstruct the best bitstring (argmax probability) ---
        let probabilities: Vec<f64> = final_state.amps.iter().map(|a| a.norm_sqr()).collect();
        let best_index = probabilities
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(i, _)| i)
            .unwrap_or(0);
        let best_bitstring: Vec<bool> = (0..ising.n).map(|q| (best_index >> q) & 1 == 1).collect();
        let best_bitstring_energy = ising.energy_index(best_index);

        Ok(QaoaResult {
            best_params: best_x,
            best_expectation,
            final_state,
            probabilities,
            best_bitstring,
            best_bitstring_energy,
            convergence,
            grad_norm_trace,
            diff_method,
        })
    }

    /// Exact parameter-shift gradient of `⟨H_C⟩` w.r.t. the QAOA angles
    /// `[γ_0..γ_{p-1}, β_0..β_{p-1}]`, via the chain rule over the underlying
    /// gate angles.
    ///
    /// Each cost gate carries angle `2γ_l·coeff` and each mixer gate `2β_l`;
    /// the per-gate parameter-shift partials are aggregated with the chain-rule
    /// factors `dθ/dparam`.
    ///
    /// # Errors
    /// Propagates backend errors.
    pub fn parameter_gradient(
        &self,
        ising: &Ising,
        ham: &DiagonalHamiltonian,
        backend: &dyn Backend,
        params: &[f64],
    ) -> Result<Vec<f64>> {
        let (gammas, betas) = Self::split_params(params, self.depth);
        let (circuit, chain) = Self::build_circuit_with_map(ising, &gammas, &betas);
        // Per-gate parameter-shift partials (one per parametric gate).
        let per_gate = parameter_shift_gradient(&circuit, ham, backend);
        debug_assert_eq!(per_gate.len(), chain.len());
        let mut grad = vec![0.0; 2 * self.depth];
        for (partial, &(param_idx, dtheta_dparam)) in per_gate.iter().zip(chain.iter()) {
            grad[param_idx] += partial * dtheta_dparam;
        }
        Ok(grad)
    }

    /// Builds the QAOA circuit and, for each parametric gate (in circuit order),
    /// the `(param_index, dθ/dparam)` chain-rule entry. Parameter indices are
    /// `0..depth` for the γ angles and `depth..2·depth` for the β angles.
    fn build_circuit_with_map(
        ising: &Ising,
        gammas: &[f64],
        betas: &[f64],
    ) -> (Circuit, Vec<(usize, f64)>) {
        let n = ising.n;
        let depth = gammas.len();
        let mut c = Circuit::new(n);
        let mut map: Vec<(usize, f64)> = Vec::new();
        for q in 0..n {
            c.push(Gate::H { q }).expect("valid qubit");
        }
        for layer in 0..depth {
            let gamma = gammas[layer];
            for (i, &h) in ising.h.iter().enumerate() {
                if h != 0.0 {
                    c.push(Gate::Rz {
                        q: i,
                        theta: 2.0 * gamma * h,
                    })
                    .expect("valid");
                    map.push((layer, 2.0 * h)); // dθ/dγ_l
                }
            }
            for (&(i, j), &jij) in &ising.j {
                if jij != 0.0 {
                    c.push(Gate::Cx {
                        control: i,
                        target: j,
                    })
                    .expect("valid");
                    c.push(Gate::Rz {
                        q: j,
                        theta: 2.0 * gamma * jij,
                    })
                    .expect("valid");
                    map.push((layer, 2.0 * jij)); // dθ/dγ_l
                    c.push(Gate::Cx {
                        control: i,
                        target: j,
                    })
                    .expect("valid");
                }
            }
            let beta = betas[layer];
            for q in 0..n {
                c.push(Gate::Rx {
                    q,
                    theta: 2.0 * beta,
                })
                .expect("valid");
                map.push((depth + layer, 2.0)); // dθ/dβ_l
            }
        }
        (c, map)
    }

    /// Seeds parameters. For `p = 1` a coarse grid search over `(γ, β)`; for
    /// `p > 1` a deterministic linear ramp schedule.
    fn seed_params(
        &self,
        ising: &Ising,
        ham: &DiagonalHamiltonian,
        backend: &dyn Backend,
    ) -> Result<Vec<f64>> {
        use std::f64::consts::PI;
        if self.depth == 1 {
            let steps = self.grid_steps.max(2);
            let mut best = (f64::INFINITY, 0.0, 0.0);
            for gi in 0..steps {
                let gamma = 2.0 * PI * (gi as f64) / (steps as f64);
                for bi in 0..steps {
                    let beta = PI * (bi as f64) / (steps as f64);
                    let (v, _) = self.expectation(ising, ham, backend, &[gamma, beta])?;
                    if v < best.0 {
                        best = (v, gamma, beta);
                    }
                }
            }
            Ok(vec![best.1, best.2])
        } else {
            // Linear ramp: gammas increase, betas decrease across layers.
            let mut params = Vec::with_capacity(2 * self.depth);
            for l in 0..self.depth {
                params.push(0.1 + 0.8 * (l as f64 + 1.0) / self.depth as f64);
            }
            for l in 0..self.depth {
                params.push(0.8 - 0.6 * (l as f64 + 1.0) / self.depth as f64);
            }
            Ok(params)
        }
    }

    /// Re-executes the circuit layer-by-layer, emitting genuine intermediate
    /// states (the actual evolving statevector) to the observer.
    fn emit_intermediate_trace<O: QaoaObserver>(
        &self,
        ising: &Ising,
        params: &[f64],
        observer: &mut O,
    ) {
        let (gammas, betas) = Self::split_params(params, self.depth);
        let n = ising.n;
        let mut state = StateVector::zero_state(n);

        // Initial superposition layer.
        let mut init = Circuit::new(n);
        for q in 0..n {
            init.push(Gate::H { q }).expect("valid qubit");
        }
        state.run(&init).expect("run init");
        observer.on_intermediate_state(0, &state);

        // One cost+mixer layer at a time.
        for layer in 0..self.depth {
            let mut lc = Circuit::new(n);
            let gamma = gammas[layer];
            for (i, &h) in ising.h.iter().enumerate() {
                if h != 0.0 {
                    lc.push(Gate::Rz {
                        q: i,
                        theta: 2.0 * gamma * h,
                    })
                    .expect("valid");
                }
            }
            for (&(i, j), &jij) in &ising.j {
                if jij != 0.0 {
                    lc.push(Gate::Cx {
                        control: i,
                        target: j,
                    })
                    .expect("valid");
                    lc.push(Gate::Rz {
                        q: j,
                        theta: 2.0 * gamma * jij,
                    })
                    .expect("valid");
                    lc.push(Gate::Cx {
                        control: i,
                        target: j,
                    })
                    .expect("valid");
                }
            }
            let beta = betas[layer];
            for q in 0..n {
                lc.push(Gate::Rx {
                    q,
                    theta: 2.0 * beta,
                })
                .expect("valid");
            }
            state.run(&lc).expect("run layer");
            observer.on_intermediate_state(layer + 1, &state);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::StatevectorBackend;
    use atlas_opt::{qubo_to_ising, BruteForce, ClassicalSolver, Qubo};
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha20Rng;

    /// Reconstructs the deterministic random MaxCut instance
    /// `rand_maxcut_n{n}_s{seed}` used by the qualification harness
    /// (examples/qaoa_gradient_qualification.rs): Erdős–Rényi edges (p = 0.5)
    /// encoded as a minimization QUBO `minimize -cut`. Returns the equivalent
    /// Ising and its exact ground energy.
    fn rand_maxcut(n: usize, seed: u64) -> (Ising, f64) {
        let mut rng = ChaCha20Rng::seed_from_u64(1000 + n as u64 * 10 + seed);
        let mut q = Qubo::zeros(n);
        for i in 0..n {
            for j in (i + 1)..n {
                if rng.gen::<f64>() < 0.5 {
                    q.add_linear(i, -1.0).unwrap();
                    q.add_linear(j, -1.0).unwrap();
                    q.add_quadratic(i, j, 2.0).unwrap();
                }
            }
        }
        let ground = BruteForce::default().solve(&q).unwrap().energy;
        (qubo_to_ising(&q), ground)
    }

    /// Regression guard for the best-seen fix: on an instance where fixed-step
    /// gradient descent is non-monotone (overshoots), `run` must return the best
    /// evaluated iterate — no worse than the seed, and equal to the minimum of
    /// the recorded convergence trace. The pre-fix code returned the last
    /// iterate and would violate both invariants here.
    #[test]
    fn qaoa_gradient_returns_best_seen_not_last_iterate() {
        let (ising, _ground) = rand_maxcut(8, 2); // overshooting instance (p=1, lr=0.1)
        let backend = StatevectorBackend;
        let qa = Qaoa {
            depth: 1,
            method: VariationalMethod::GradientDescent {
                learning_rate: 0.1,
                steps: 80,
            },
            ..Default::default()
        };
        let res = qa.run(&ising, &backend, &mut NullObserver).unwrap();

        let seed_exp = res.convergence[0];
        let min_traj = res
            .convergence
            .iter()
            .cloned()
            .fold(f64::INFINITY, f64::min);

        // Returned expectation is the best evaluated iterate (= min of trace).
        assert!(
            (res.best_expectation - min_traj).abs() < 1e-9,
            "best_expectation {} should equal min trajectory {}",
            res.best_expectation,
            min_traj
        );
        // ...and never worse than the (already strong) grid seed.
        assert!(
            res.best_expectation <= seed_exp + 1e-9,
            "best_expectation {} must not exceed seed {}",
            res.best_expectation,
            seed_exp
        );
        // This instance genuinely overshoots: the raw descent left the minimum,
        // so the best iterate is strictly better than the final recorded value.
        let last_traj = *res.convergence.last().unwrap();
        assert!(
            min_traj < last_traj - 1e-6,
            "expected a non-monotone (overshooting) descent: min {min_traj} vs last {last_traj}"
        );
    }

    /// Headline correctness: on a non-monotone instance where the pre-fix path
    /// returned a wrong bitstring (optimality gap up to 1.0), returning the
    /// best-seen iterate recovers the exact classical optimum — matching the
    /// Nelder–Mead reference.
    #[test]
    fn qaoa_gradient_recovers_optimum_where_fixed_step_overshoots() {
        // Both instances had a pre-fix optimality gap of 1.0 (completely wrong
        // bitstring); the best-seen fix recovers the exact optimum.
        for &(n, seed) in &[(8usize, 2u64), (10, 3)] {
            let (ising, ground) = rand_maxcut(n, seed);
            let backend = StatevectorBackend;
            let qa = Qaoa {
                depth: 1,
                method: VariationalMethod::GradientDescent {
                    learning_rate: 0.1,
                    steps: 80,
                },
                ..Default::default()
            };
            let res = qa.run(&ising, &backend, &mut NullObserver).unwrap();
            assert!(
                (res.best_bitstring_energy - ground).abs() < 1e-9,
                "n{n}_s{seed}: recovered energy {} vs ground {}",
                res.best_bitstring_energy,
                ground
            );
        }
    }

    /// The best-seen result must match the Nelder–Mead reference bitstring energy
    /// on these MaxCut instances (both should reach the exact optimum).
    #[test]
    fn qaoa_gradient_matches_nelder_mead_reference_bitstring() {
        for &(n, seed) in &[(6usize, 1u64), (8, 2)] {
            let (ising, _ground) = rand_maxcut(n, seed);
            let backend = StatevectorBackend;
            let nm = Qaoa {
                depth: 1,
                method: VariationalMethod::NelderMead,
                ..Default::default()
            };
            let gd = Qaoa {
                depth: 1,
                method: VariationalMethod::GradientDescent {
                    learning_rate: 0.1,
                    steps: 80,
                },
                ..Default::default()
            };
            let r_nm = nm.run(&ising, &backend, &mut NullObserver).unwrap();
            let r_gd = gd.run(&ising, &backend, &mut NullObserver).unwrap();
            assert!(
                (r_nm.best_bitstring_energy - r_gd.best_bitstring_energy).abs() < 1e-9,
                "n{n}_s{seed}: NM {} vs GD {}",
                r_nm.best_bitstring_energy,
                r_gd.best_bitstring_energy
            );
        }
    }

    /// The fix changes only the RETURNED point, not the descent dynamics: the
    /// convergence trace and gradient-norm trace are still produced per step, and
    /// the run remains fully deterministic.
    #[test]
    fn qaoa_gradient_preserves_traces_and_determinism() {
        let (ising, _) = rand_maxcut(8, 2);
        let backend = StatevectorBackend;
        let qa = Qaoa {
            depth: 1,
            method: VariationalMethod::GradientDescent {
                learning_rate: 0.1,
                steps: 80,
            },
            ..Default::default()
        };
        let a = qa.run(&ising, &backend, &mut NullObserver).unwrap();
        let b = qa.run(&ising, &backend, &mut NullObserver).unwrap();
        assert_eq!(a.convergence, b.convergence, "trajectory deterministic");
        assert_eq!(a.grad_norm_trace, b.grad_norm_trace, "grad trace deterministic");
        assert_eq!(a.best_params, b.best_params, "returned params deterministic");
        assert_eq!(a.diff_method, "parameter_shift");
        assert_eq!(
            a.convergence.len(),
            a.grad_norm_trace.len(),
            "one objective + grad-norm sample per step"
        );
        assert!(a.grad_norm_trace.iter().all(|g| g.is_finite() && *g >= 0.0));
    }
}
