//! Noise-aware simulation via depolarizing quantum trajectories.
//!
//! A hardware-readiness capability: approximate noisy execution by Monte Carlo
//! trajectories over the pure-state simulator. After each gate, each touched
//! qubit suffers a depolarizing error (a uniformly random `X`/`Y`/`Z`) with
//! probability `p`. Averaging an observable over many seeded trajectories
//! approximates the noisy expectation. The noiseless limit (`p = 0`) recovers
//! the exact statevector result.
//!
//! This is a local, $0 simulation technique — not physical hardware and not a
//! substitute for a full density-matrix simulator, but a genuine, honest
//! noise-aware estimate with explicit provenance.

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;

use crate::gate::Gate;
use crate::statevector::StateVector;
use atlas_opt::Ising;

/// Applies a uniformly random Pauli to `q` on the state (depolarizing kick).
fn random_pauli(sv: &mut StateVector, q: usize, rng: &mut ChaCha20Rng) {
    match rng.gen_range(0u8..3) {
        0 => sv.apply(&Gate::X { q }),
        1 => sv.apply(&Gate::Y { q }),
        _ => sv.apply(&Gate::Z { q }),
    }
}

/// Runs one noisy trajectory of `circuit` and returns the resulting state.
fn trajectory(circuit: &crate::Circuit, p: f64, rng: &mut ChaCha20Rng) -> StateVector {
    let mut sv = StateVector::zero_state(circuit.n_qubits);
    for g in &circuit.gates {
        sv.apply(g);
        if p > 0.0 {
            for q in g.qubits() {
                if rng.gen::<f64>() < p {
                    random_pauli(&mut sv, q, rng);
                }
            }
        }
    }
    sv
}

/// Noisy expectation of a diagonal Ising Hamiltonian, averaged over `shots`
/// depolarizing trajectories (seeded → reproducible). Each trajectory samples
/// one measured bitstring and scores its energy.
///
/// At `p = 0` this converges to the exact `⟨H⟩` (Monte Carlo over the clean
/// measurement distribution).
#[must_use]
pub fn noisy_ising_expectation(
    circuit: &crate::Circuit,
    ising: &Ising,
    p: f64,
    shots: usize,
    seed: u64,
) -> f64 {
    let mut rng = ChaCha20Rng::seed_from_u64(seed);
    let mut total = 0.0;
    let shots = shots.max(1);
    for _ in 0..shots {
        let sv = trajectory(circuit, p, &mut rng);
        // Sample a measured basis state from |amp|^2.
        let r: f64 = rng.gen::<f64>();
        let mut acc = 0.0;
        let mut measured = sv.amps.len() - 1;
        for (i, a) in sv.amps.iter().enumerate() {
            acc += a.norm_sqr();
            if r <= acc {
                measured = i;
                break;
            }
        }
        total += ising.energy_index(measured);
    }
    total / shots as f64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Circuit, DiagonalHamiltonian, Gate};
    use atlas_opt::{qubo_to_ising, Qubo};

    fn ising_2q() -> Ising {
        let mut q = Qubo::zeros(2);
        q.add_linear(0, 1.0).unwrap();
        q.add_quadratic(0, 1, -2.0).unwrap();
        qubo_to_ising(&q)
    }

    #[test]
    fn noiseless_limit_recovers_exact_expectation() {
        let ising = ising_2q();
        let ham = DiagonalHamiltonian::from_ising(ising.clone());
        // A superposition circuit.
        let mut c = Circuit::new(2);
        c.push(Gate::H { q: 0 }).unwrap();
        c.push(Gate::Ry { q: 1, theta: 0.9 }).unwrap();
        let exact = ham.expectation(&StateVector::execute(&c).unwrap());
        let noisy0 = noisy_ising_expectation(&c, &ising, 0.0, 20_000, 7);
        // Monte Carlo over the clean distribution → exact within sampling error.
        assert!(
            (noisy0 - exact).abs() < 0.1,
            "noisy0 {noisy0} vs exact {exact}"
        );
    }

    #[test]
    fn noise_moves_expectation_toward_uniform_average() {
        let ising = ising_2q();
        // Uniform average energy over all basis states.
        let dim = 1usize << 2;
        let uniform_avg: f64 = (0..dim).map(|k| ising.energy_index(k)).sum::<f64>() / dim as f64;
        let mut c = Circuit::new(2);
        c.push(Gate::H { q: 0 }).unwrap();
        c.push(Gate::Cx {
            control: 0,
            target: 1,
        })
        .unwrap();
        let clean = noisy_ising_expectation(&c, &ising, 0.0, 20_000, 1);
        let heavy = noisy_ising_expectation(&c, &ising, 0.6, 20_000, 1);
        // Heavy depolarizing noise pulls the expectation toward the uniform mean.
        assert!(
            (heavy - uniform_avg).abs() < (clean - uniform_avg).abs() + 1e-9,
            "heavy {heavy} should be nearer uniform {uniform_avg} than clean {clean}"
        );
    }

    #[test]
    fn deterministic_for_fixed_seed() {
        let ising = ising_2q();
        let mut c = Circuit::new(2);
        c.push(Gate::H { q: 0 }).unwrap();
        let a = noisy_ising_expectation(&c, &ising, 0.3, 1000, 42);
        let b = noisy_ising_expectation(&c, &ising, 0.3, 1000, 42);
        assert_eq!(a, b);
    }
}
