//! Grover search and amplitude amplification (M4.2).
//!
//! The native path applies the exact phase oracle (phase-flip on marked basis
//! states) and the diffusion operator (inversion about the mean) directly on the
//! statevector — correct for any `n` and any set of marked states, and the
//! independent reference validated against the analytic success probability
//! `sin²((2k+1)θ)` and classical exhaustive search.
//!
//! A gate-circuit builder is provided for small single-marked instances
//! (`n ≤ 3`, using `CZ`/decomposed `CCZ`) so Grover also executes across
//! frameworks; larger / multi-marked instances use the native reference.

use atlas_core::Complex64;
use atlas_quantum::{Circuit, Gate, StateVector};

/// Phase-flips the marked basis states in place (the oracle `U_f`).
fn apply_oracle(sv: &mut StateVector, marked: &[usize]) {
    for &m in marked {
        sv.amps[m] = -sv.amps[m];
    }
}

/// Diffusion operator `2|s⟩⟨s| − I` (inversion about the mean) in place.
fn apply_diffusion(sv: &mut StateVector) {
    let n = sv.amps.len();
    let mean: Complex64 =
        sv.amps.iter().copied().sum::<Complex64>() / Complex64::new(n as f64, 0.0);
    for a in sv.amps.iter_mut() {
        *a = Complex64::new(2.0, 0.0) * mean - *a;
    }
}

/// The optimal number of Grover iterations for `num_marked` of `2^n` states.
#[must_use]
pub fn optimal_iterations(n: usize, num_marked: usize) -> usize {
    let dim = (1usize << n) as f64;
    let m = num_marked.max(1) as f64;
    let theta = (m / dim).sqrt().asin();
    ((std::f64::consts::FRAC_PI_2 / theta - 1.0) / 2.0)
        .round()
        .max(0.0) as usize
}

/// Analytic success probability after `k` iterations.
#[must_use]
pub fn analytic_success(n: usize, num_marked: usize, k: usize) -> f64 {
    let dim = (1usize << n) as f64;
    let theta = (num_marked.max(1) as f64 / dim).sqrt().asin();
    let angle = (2 * k + 1) as f64 * theta;
    angle.sin().powi(2)
}

/// Result of a Grover run.
#[derive(Debug, Clone)]
pub struct GroverResult {
    /// Iterations applied.
    pub iterations: usize,
    /// Final basis-state probabilities.
    pub probabilities: Vec<f64>,
    /// Total probability on marked states (measured success probability).
    pub success_probability: f64,
    /// Most probable basis state.
    pub argmax: usize,
    /// Oracle-query count (one per iteration).
    pub oracle_queries: usize,
}

/// Runs Grover natively for any `n` and marked set.
#[must_use]
pub fn grover_search(n: usize, marked: &[usize], iterations: usize) -> GroverResult {
    let mut sv = StateVector::zero_state(n);
    // Uniform superposition.
    let mut init = Circuit::new(n);
    for q in 0..n {
        init.push(Gate::H { q }).expect("valid");
    }
    sv.run(&init).expect("init");
    for _ in 0..iterations {
        apply_oracle(&mut sv, marked);
        apply_diffusion(&mut sv);
    }
    let probabilities: Vec<f64> = sv.amps.iter().map(|a| a.norm_sqr()).collect();
    let success_probability = marked.iter().map(|&m| probabilities[m]).sum();
    let argmax = probabilities
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .map(|(i, _)| i)
        .unwrap_or(0);
    GroverResult {
        iterations,
        probabilities,
        success_probability,
        argmax,
        oracle_queries: iterations,
    }
}

// --- Gate-circuit builder (cross-framework, small single-marked instances) ---

/// Toffoli (CCX) decomposition into H/T/Phase/CX (controls `a`,`b`, target `t`).
fn push_ccx(c: &mut Circuit, a: usize, b: usize, t: usize) {
    use std::f64::consts::FRAC_PI_4;
    let tdg = -FRAC_PI_4;
    c.push(Gate::H { q: t }).unwrap();
    c.push(Gate::Cx {
        control: b,
        target: t,
    })
    .unwrap();
    c.push(Gate::Phase { q: t, lambda: tdg }).unwrap();
    c.push(Gate::Cx {
        control: a,
        target: t,
    })
    .unwrap();
    c.push(Gate::T { q: t }).unwrap();
    c.push(Gate::Cx {
        control: b,
        target: t,
    })
    .unwrap();
    c.push(Gate::Phase { q: t, lambda: tdg }).unwrap();
    c.push(Gate::Cx {
        control: a,
        target: t,
    })
    .unwrap();
    c.push(Gate::T { q: b }).unwrap();
    c.push(Gate::T { q: t }).unwrap();
    c.push(Gate::Cx {
        control: a,
        target: b,
    })
    .unwrap();
    c.push(Gate::H { q: t }).unwrap();
    c.push(Gate::T { q: a }).unwrap();
    c.push(Gate::Phase { q: b, lambda: tdg }).unwrap();
    c.push(Gate::Cx {
        control: a,
        target: b,
    })
    .unwrap();
}

/// Multi-controlled-Z phase flip on `|1…1⟩` of the given qubits (n ≤ 3).
fn push_mcz(c: &mut Circuit, qubits: &[usize]) {
    match qubits.len() {
        1 => c.push(Gate::Z { q: qubits[0] }).unwrap(),
        2 => c
            .push(Gate::Cz {
                q0: qubits[0],
                q1: qubits[1],
            })
            .unwrap(),
        3 => {
            // CCZ = H(t)·CCX·H(t).
            let t = qubits[2];
            c.push(Gate::H { q: t }).unwrap();
            push_ccx(c, qubits[0], qubits[1], t);
            c.push(Gate::H { q: t }).unwrap();
            c
        }
        _ => panic!("gate-circuit Grover supports n ≤ 3"),
    };
}

/// Builds a Grover gate circuit for a single marked state (n ≤ 3), performing
/// `iterations` amplitude-amplification rounds. Executable on all backends.
#[must_use]
pub fn grover_circuit(n: usize, marked: usize, iterations: usize) -> Circuit {
    assert!(
        n <= 3,
        "gate-circuit Grover supports n ≤ 3; use grover_search for larger"
    );
    let all: Vec<usize> = (0..n).collect();
    let mut c = Circuit::new(n);
    for q in 0..n {
        c.push(Gate::H { q }).unwrap();
    }
    for _ in 0..iterations {
        // Oracle: X on bits that are 0 in `marked`, MCZ, undo X.
        let flip: Vec<usize> = (0..n).filter(|&q| (marked >> q) & 1 == 0).collect();
        for &q in &flip {
            c.push(Gate::X { q }).unwrap();
        }
        push_mcz(&mut c, &all);
        for &q in &flip {
            c.push(Gate::X { q }).unwrap();
        }
        // Diffusion: H^n, X^n, MCZ, X^n, H^n.
        for q in 0..n {
            c.push(Gate::H { q }).unwrap();
        }
        for q in 0..n {
            c.push(Gate::X { q }).unwrap();
        }
        push_mcz(&mut c, &all);
        for q in 0..n {
            c.push(Gate::X { q }).unwrap();
        }
        for q in 0..n {
            c.push(Gate::H { q }).unwrap();
        }
    }
    c
}

/// Builds a general Grover gate circuit for a single marked state and any `n`,
/// using ancilla-assisted multi-controlled-Z. Qubits `0..n` are the search
/// register; qubits `n..n+mcz_ancillas(n)` are ancillas (restored to `|0⟩`).
/// Executable on all backends. Returns `(circuit, n_ancilla)`.
#[must_use]
pub fn grover_circuit_general(n: usize, marked: usize, iterations: usize) -> (Circuit, usize) {
    use crate::mcx::{mcz_ancillas, push_mcz};
    let n_anc = mcz_ancillas(n);
    let total = n + n_anc;
    let search: Vec<usize> = (0..n).collect();
    let ancillas: Vec<usize> = (n..total).collect();
    let mut c = Circuit::new(total);
    for &q in &search {
        c.push(Gate::H { q }).unwrap();
    }
    for _ in 0..iterations {
        // Oracle on the marked state.
        let flip: Vec<usize> = (0..n).filter(|&q| (marked >> q) & 1 == 0).collect();
        for &q in &flip {
            c.push(Gate::X { q }).unwrap();
        }
        push_mcz(&mut c, &search, &ancillas);
        for &q in &flip {
            c.push(Gate::X { q }).unwrap();
        }
        // Diffusion.
        for &q in &search {
            c.push(Gate::H { q }).unwrap();
        }
        for &q in &search {
            c.push(Gate::X { q }).unwrap();
        }
        push_mcz(&mut c, &search, &ancillas);
        for &q in &search {
            c.push(Gate::X { q }).unwrap();
        }
        for &q in &search {
            c.push(Gate::H { q }).unwrap();
        }
    }
    (c, n_anc)
}

/// Marginal probabilities over the first `n` (search) qubits of a statevector
/// that also contains ancilla qubits.
#[must_use]
pub fn search_marginal(sv: &StateVector, n: usize) -> Vec<f64> {
    let dim_search = 1usize << n;
    let mut marg = vec![0.0; dim_search];
    for (idx, a) in sv.amps.iter().enumerate() {
        marg[idx & (dim_search - 1)] += a.norm_sqr();
    }
    marg
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_marked_three_qubits_amplifies() {
        // N=8, one marked state. Optimal ~2 iterations, success > 0.9.
        let n = 3;
        let marked = vec![5];
        let k = optimal_iterations(n, 1);
        let res = grover_search(n, &marked, k);
        assert_eq!(res.argmax, 5);
        assert!(
            res.success_probability > 0.9,
            "p={}",
            res.success_probability
        );
        // Matches analytic success probability.
        let analytic = analytic_success(n, 1, k);
        assert!((res.success_probability - analytic).abs() < 1e-9);
    }

    #[test]
    fn multiple_marked_states() {
        // N=16, two marked. Success concentrated on the marked set.
        let n = 4;
        let marked = vec![3, 12];
        let k = optimal_iterations(n, 2);
        let res = grover_search(n, &marked, k);
        assert!(
            res.success_probability > 0.9,
            "p={}",
            res.success_probability
        );
        assert!(marked.contains(&res.argmax));
        // Classical exhaustive search would scan all 16; Grover used k queries.
        assert!(res.oracle_queries <= 4);
    }

    #[test]
    fn general_ancilla_circuit_matches_native_beyond_three_qubits() {
        // n=4 and n=5 Grover via ancilla-assisted MCZ, marginal over search
        // qubits must match the native reference (ancillas restored to |0>).
        for n in 4..=5 {
            let marked = (1usize << n) - 2; // |1..10>, a non-trivial pattern
            let k = optimal_iterations(n, 1);
            let native = grover_search(n, &[marked], k);
            let (circ, _n_anc) = grover_circuit_general(n, marked, k);
            let sv = StateVector::execute(&circ).unwrap();
            let marg = search_marginal(&sv, n);
            for (a, b) in native.probabilities.iter().zip(marg.iter()) {
                assert!((a - b).abs() < 1e-9, "n={n}: native {a} vs gate {b}");
            }
            // Success probability on the marked state is high.
            assert!(marg[marked] > 0.6, "n={n} marked p={}", marg[marked]);
        }
    }

    #[test]
    fn gate_circuit_matches_native_for_small_n() {
        for n in 1..=3 {
            let marked = (1usize << n) - 1; // |1..1>
            let k = optimal_iterations(n, 1);
            let native = grover_search(n, &[marked], k);
            let sv = StateVector::execute(&grover_circuit(n, marked, k)).unwrap();
            let gate_probs: Vec<f64> = sv.amps.iter().map(|a| a.norm_sqr()).collect();
            for (a, b) in native.probabilities.iter().zip(gate_probs.iter()) {
                assert!((a - b).abs() < 1e-9, "n={n}: native {a} vs gate {b}");
            }
        }
    }
}
