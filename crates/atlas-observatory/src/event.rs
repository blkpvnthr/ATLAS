//! Versioned runtime event contracts for the Quantum Observatory.
//!
//! Every event is wrapped in an [`ObservatoryEvent`] envelope carrying a schema
//! version and a monotonic `sequence` number. `sequence` is the deterministic
//! ordering key used by replay; the optional `wall_clock_ns` is informational
//! and is excluded from replay-equality checks.
//!
//! These contracts are the backend surface a future GLACIAL frontend (and the
//! signature 3-D Q-sphere) consumes. They are deliberately self-describing and
//! frontend-friendly: complex amplitudes are carried as parallel real/imag
//! arrays rather than a complex type.

use atlas_quantum::Circuit;
use serde::{Deserialize, Serialize};

/// Current event schema version. Bump on any breaking payload change.
pub const SCHEMA_VERSION: u32 = 1;

/// Explicit provenance of where a result came from.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecutionProvenance {
    /// True if produced by classical simulation.
    pub simulated: bool,
    /// True if produced by physical quantum hardware.
    pub physical: bool,
    /// Backend identifier (e.g. `"atlas-statevector-f64"`).
    pub backend: String,
}

/// The payload of an Observatory event.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum EventPayload {
    /// An algorithm was selected for a workload.
    AlgorithmSelected {
        /// Algorithm name (e.g. `"qaoa"`).
        algorithm: String,
        /// Why it was selected.
        rationale: String,
        /// Problem size in qubits.
        n_qubits: usize,
    },
    /// ATLAS switched algorithms mid-run (drives the visualization to adapt).
    AlgorithmTransition {
        /// Previous algorithm.
        from: String,
        /// New algorithm.
        to: String,
    },
    /// A circuit was defined/compiled.
    CircuitDefined {
        /// The full circuit (serde-serializable gate list).
        circuit: Circuit,
    },
    /// Variational parameters were updated.
    ParameterUpdate {
        /// Outer optimization iteration.
        iteration: usize,
        /// Parameter vector (e.g. QAOA γ/β).
        params: Vec<f64>,
    },
    /// Basis-state measurement probabilities `|amp_k|²`.
    BasisProbabilities {
        /// Probabilities indexed by basis state (little-endian).
        probabilities: Vec<f64>,
    },
    /// Complex amplitudes and relative phases (drives the Q-sphere).
    Amplitudes {
        /// Real parts.
        real: Vec<f64>,
        /// Imaginary parts.
        imag: Vec<f64>,
        /// Relative phase per basis state vs a reference (None if negligible).
        relative_phases: Vec<Option<f64>>,
    },
    /// An entanglement metric for a subsystem partition.
    EntanglementMetrics {
        /// Qubits forming subsystem A.
        partition: Vec<usize>,
        /// Von Neumann entropy of A, in bits.
        entropy_bits: f64,
    },
    /// Hamiltonian expectation value `⟨ψ|H|ψ⟩`.
    HamiltonianExpectation {
        /// The expectation value.
        value: f64,
    },
    /// Optimization convergence tracking.
    OptimizationConvergence {
        /// Iteration index.
        iteration: usize,
        /// Best objective value so far.
        best_value: f64,
    },
    /// Metadata describing the simulation representation and accuracy.
    SimulationMetadata {
        /// Representation (e.g. `"statevector"`).
        representation: String,
        /// Numeric precision (e.g. `"f64"`).
        precision: String,
        /// Qubit count.
        n_qubits: usize,
        /// Whether the simulation is exact (no truncation/noise).
        exact: bool,
    },
    /// A resource limit was hit (the digital twin rejected a circuit).
    ResourceLimit {
        /// Which resource.
        resource: String,
        /// Bytes required.
        required_bytes: u64,
        /// Budget in bytes.
        budget_bytes: u64,
    },
    /// A reference to a persisted state snapshot.
    StateSnapshotRef {
        /// Snapshot identifier.
        snapshot_id: String,
        /// Qubit count of the snapshot.
        n_qubits: usize,
    },
    /// Marks the boundary of a replayed execution.
    ReplayMarker {
        /// Free-form note.
        note: String,
    },
    /// Explicit simulated-vs-physical provenance.
    Provenance(ExecutionProvenance),
}

/// A versioned event envelope.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ObservatoryEvent {
    /// Schema version at emission time.
    pub schema_version: u32,
    /// Monotonic sequence number (deterministic ordering key).
    pub sequence: u64,
    /// Optional wall-clock timestamp in nanoseconds since the Unix epoch.
    /// `None` in deterministic mode. Excluded from [`ObservatoryEvent::replay_eq`].
    pub wall_clock_ns: Option<u64>,
    /// The payload.
    pub payload: EventPayload,
}

impl ObservatoryEvent {
    /// Equality for replay purposes: compares everything except `wall_clock_ns`.
    #[must_use]
    pub fn replay_eq(&self, other: &Self) -> bool {
        self.schema_version == other.schema_version
            && self.sequence == other.sequence
            && self.payload == other.payload
    }
}
