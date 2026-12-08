//! # atlas-interop
//!
//! The canonical multi-framework execution interface for ATLAS.
//!
//! One circuit representation (`atlas_quantum::Circuit`), one execution contract
//! ([`protocol`]), and one trait ([`QuantumExecutor`]) span the Rust-native
//! statevector simulator and external framework backends (Qiskit/Cirq/PennyLane)
//! reached over a subprocess JSON interop contract.
//!
//! - [`protocol`]: request/response types matching `atlas_bridge.worker`.
//! - [`executor`]: [`NativeExecutor`], [`SubprocessExecutor`], and the common
//!   [`QuantumExecutor`] trait.
//! - [`registry`]: backend discovery and deterministic autonomous selection.
//!
//! Framework backends require the Python environment under `python/`; the native
//! backend has no external dependency and is the independent reference.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod executor;
pub mod persistent;
pub mod pool;
pub mod protocol;
pub mod registry;

pub use executor::{
    probe_capabilities, AnyExecutor, BridgeConfig, ExecutionOutcome, NativeExecutor,
    QuantumExecutor, SubprocessExecutor,
};
pub use persistent::PersistentWorker;
pub use pool::{PoolWorker, WorkerPool};
pub use protocol::{
    ErrorPayload, ExecutionRequest, ExecutionResponse, IsingPayload, Provenance, QaoaParams,
    RequestKind, StatevectorPayload, CONTRACT_VERSION,
};
pub use registry::{
    select, BackendDescriptor, ExecutionRequirements, Registry, Selection, SelectionPolicy,
};

/// Computes state fidelity `|⟨a|b⟩|²` between two statevectors (global-phase
/// invariant). Used for cross-framework numerical verification.
#[must_use]
pub fn state_fidelity(a: &[atlas_core::Complex64], b: &[atlas_core::Complex64]) -> f64 {
    let overlap: atlas_core::Complex64 = a.iter().zip(b.iter()).map(|(x, y)| x.conj() * y).sum();
    overlap.norm_sqr()
}

#[cfg(test)]
mod tests {
    use super::*;
    use atlas_core::Complex64;

    #[test]
    fn fidelity_of_identical_states_is_one() {
        let a = vec![Complex64::new(0.6, 0.0), Complex64::new(0.8, 0.0)];
        assert!((state_fidelity(&a, &a) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn fidelity_invariant_under_global_phase() {
        let a = vec![Complex64::new(0.6, 0.0), Complex64::new(0.8, 0.0)];
        let phase = Complex64::new(0.0, 1.0); // i
        let b: Vec<_> = a.iter().map(|x| x * phase).collect();
        assert!((state_fidelity(&a, &b) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn native_executor_runs_bell_state() {
        use atlas_quantum::{Circuit, Gate};
        let mut c = Circuit::new(2);
        c.push(Gate::H { q: 0 }).unwrap();
        c.push(Gate::Cx {
            control: 0,
            target: 1,
        })
        .unwrap();
        let exec = NativeExecutor::default();
        let out = exec.run(&c, None).unwrap();
        let sv = out.statevector.unwrap();
        let inv = std::f64::consts::FRAC_1_SQRT_2;
        assert!((sv[0].re - inv).abs() < 1e-9);
        assert!((sv[3].re - inv).abs() < 1e-9);
        assert_eq!(out.backend_id, "rust.statevector");
    }
}
