//! General multi-controlled gates via ancilla-assisted decomposition (M4.1).
//!
//! A multi-controlled-Z on `m` qubits (phase-flip on `|1…1⟩`) is decomposed into
//! Toffoli (CCX) gates using an ancilla "v-chain": the logical AND of the first
//! `m-1` qubits is computed into `m-2` ancillas, a `CZ` applies the phase, and
//! the ancillas are uncomputed (restored to `|0⟩`). The decomposition uses only
//! `H`/`T`/`Phase`/`CX`/`CZ`, so it executes on every backend — enabling
//! cross-framework Grover / amplitude amplification for any `n`.

use atlas_quantum::{Circuit, Gate};

/// Toffoli (CCX) with controls `a`,`b` and target `t` — standard H/T/Phase/CX
/// decomposition.
pub fn push_ccx(c: &mut Circuit, a: usize, b: usize, t: usize) {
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

/// Number of ancillas required for a multi-controlled-Z over `m` qubits.
#[must_use]
pub fn mcz_ancillas(m: usize) -> usize {
    m.saturating_sub(2)
}

/// Appends a multi-controlled-Z (phase-flip on all-ones of `qubits`) using the
/// provided `ancillas` (must be `|0⟩` and are restored to `|0⟩`). Requires
/// `ancillas.len() >= mcz_ancillas(qubits.len())`.
pub fn push_mcz(c: &mut Circuit, qubits: &[usize], ancillas: &[usize]) {
    let m = qubits.len();
    match m {
        0 => {}
        1 => {
            c.push(Gate::Z { q: qubits[0] }).unwrap();
        }
        2 => {
            c.push(Gate::Cz {
                q0: qubits[0],
                q1: qubits[1],
            })
            .unwrap();
        }
        _ => {
            assert!(
                ancillas.len() >= m - 2,
                "insufficient ancillas for {m}-qubit MCZ"
            );
            // Compute AND of qubits[0..m-1] into the ancilla chain.
            push_ccx(c, qubits[0], qubits[1], ancillas[0]);
            for i in 1..(m - 2) {
                push_ccx(c, ancillas[i - 1], qubits[i + 1], ancillas[i]);
            }
            // Phase flip conditioned on the full AND and the last qubit.
            c.push(Gate::Cz {
                q0: ancillas[m - 3],
                q1: qubits[m - 1],
            })
            .unwrap();
            // Uncompute the ancilla chain.
            for i in (1..(m - 2)).rev() {
                push_ccx(c, ancillas[i - 1], qubits[i + 1], ancillas[i]);
            }
            push_ccx(c, qubits[0], qubits[1], ancillas[0]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use atlas_quantum::StateVector;

    /// A multi-controlled-Z should flip the phase of |1..1> on the control
    /// qubits and leave ancillas in |0>, for any m.
    #[test]
    fn mcz_flips_all_ones_and_restores_ancillas() {
        for m in 1..=5 {
            let anc = mcz_ancillas(m);
            let n = m + anc;
            let ancillas: Vec<usize> = (m..n).collect();
            let qubits: Vec<usize> = (0..m).collect();

            // Prepare |1..1>_control ⊗ |0>_ancilla, apply MCZ → global phase -1.
            let mut circ = Circuit::new(n);
            for &q in &qubits {
                circ.push(Gate::X { q }).unwrap();
            }
            push_mcz(&mut circ, &qubits, &ancillas);
            let sv = StateVector::execute(&circ).unwrap();
            // The only nonzero amplitude is the all-controls-one, ancillas-zero
            // basis state, with amplitude -1.
            let idx = (0..m).fold(0usize, |acc, q| acc | (1 << q));
            assert!(
                (sv.amps[idx] + atlas_core::Complex64::new(1.0, 0.0)).norm() < 1e-9,
                "m={m}: amp={}",
                sv.amps[idx]
            );
            // Norm preserved and concentrated on that single state (ancillas |0>).
            assert!((sv.norm_sqr() - 1.0).abs() < 1e-9);
            assert!(
                (sv.amps[idx].norm_sqr() - 1.0).abs() < 1e-9,
                "m={m}: ancillas not restored"
            );
        }
    }

    #[test]
    fn mcz_is_identity_off_all_ones() {
        // On |0..0>, MCZ does nothing.
        let m = 4;
        let anc = mcz_ancillas(m);
        let n = m + anc;
        let ancillas: Vec<usize> = (m..n).collect();
        let qubits: Vec<usize> = (0..m).collect();
        let mut circ = Circuit::new(n);
        push_mcz(&mut circ, &qubits, &ancillas);
        let sv = StateVector::execute(&circ).unwrap();
        assert!((sv.amps[0] - atlas_core::Complex64::new(1.0, 0.0)).norm() < 1e-9);
    }
}
