//! Backend execution contract.
//!
//! A [`Backend`] executes a [`Circuit`] and returns the resulting statevector,
//! together with explicit provenance (simulated vs physical). This cycle ships
//! only the exact classical [`StatevectorBackend`]; a physical backend would
//! implement the same trait but set `physical = true`.

use atlas_core::Result;
use atlas_quantum::{Circuit, StateVector};

/// Provenance of a backend execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendProvenance {
    /// Backend identifier.
    pub backend: String,
    /// True if produced by classical simulation.
    pub simulated: bool,
    /// True if produced by physical quantum hardware.
    pub physical: bool,
    /// Representation (e.g. `"statevector"`).
    pub representation: String,
    /// Numeric precision (e.g. `"f64"`).
    pub precision: String,
    /// Whether the result is exact (no truncation/noise).
    pub exact: bool,
}

/// A circuit execution backend.
pub trait Backend {
    /// Returns the backend's provenance descriptor.
    fn provenance(&self) -> BackendProvenance;

    /// Executes a circuit from the all-zero state, returning the final state.
    ///
    /// # Errors
    /// Backend-specific execution errors.
    fn execute(&self, circuit: &Circuit) -> Result<StateVector>;
}

/// Exact double-precision statevector backend.
#[derive(Debug, Clone, Default)]
pub struct StatevectorBackend;

impl Backend for StatevectorBackend {
    fn provenance(&self) -> BackendProvenance {
        BackendProvenance {
            backend: "atlas-statevector-f64".into(),
            simulated: true,
            physical: false,
            representation: "statevector".into(),
            precision: "f64".into(),
            exact: true,
        }
    }

    fn execute(&self, circuit: &Circuit) -> Result<StateVector> {
        StateVector::execute(circuit)
    }
}
