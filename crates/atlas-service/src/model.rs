//! Canonical service contract types (M10 §5–§7).
//!
//! These serde types are the single source of truth for the HTTP/WebSocket
//! wire format consumed by the GLACIAL frontend and by C-Engine. They **reuse**
//! the engine's domain semantics (circuits, representations, verdicts, zero-cost
//! policy) rather than re-deriving any computation.
//!
//! Two request families share one lifecycle, event, and evidence pipeline:
//! [`ExperimentRequest`] (an Observatory-oriented quantum experiment) and
//! [`crate::workload::OptimizationRequest`] (a domain-independent optimization
//! workload). Both resolve into a [`RunRecord`].

use serde::{Deserialize, Serialize};

/// Schema version string stamped on every event and run record.
pub const SCHEMA_VERSION: &str = "atlas.v1";

/// Durable execution-lifecycle state (M10 §6). Transitions are explicit and
/// validated in `runtime`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunStatus {
    /// Accepted, not yet validated.
    Submitted,
    /// Being validated (admission, policy).
    Validating,
    /// Admitted, waiting for a worker slot.
    Queued,
    /// Executing on the selected backend.
    Running,
    /// Executed; numerical verification in progress.
    Verifying,
    /// Finished successfully.
    Completed,
    /// Failed during execution/verification.
    Failed,
    /// Cancelled by the client.
    Cancelled,
    /// Rejected at admission (policy/resource/validation).
    Rejected,
}

impl RunStatus {
    /// Whether this is a terminal state (no further transitions).
    #[must_use]
    pub fn is_terminal(self) -> bool {
        matches!(
            self,
            RunStatus::Completed | RunStatus::Failed | RunStatus::Cancelled | RunStatus::Rejected
        )
    }
}

/// A structured API error (never leaks secrets/infra config).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApiError {
    /// Stable machine-readable code.
    pub code: String,
    /// Human-readable message.
    pub message: String,
}

impl ApiError {
    /// Builds an error.
    pub fn new(code: &str, message: impl Into<String>) -> Self {
        Self {
            code: code.into(),
            message: message.into(),
        }
    }
}

/// An experiment submission (M10 §13 Algorithm Laboratory).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExperimentRequest {
    /// Algorithm id: `ghz`, `qft`, `grover`, `qaoa`, `vqe`, or `custom`.
    pub algorithm: String,
    /// Number of qubits.
    pub qubits: usize,
    /// Algorithm-specific parameters (free-form, validated per algorithm).
    #[serde(default)]
    pub params: serde_json::Value,
    /// Requested backend preference (e.g. `native`, `qiskit.aer`). Optional.
    #[serde(default)]
    pub backend: Option<String>,
    /// Requested simulation representation: `auto`, `exact_statevector`,
    /// `complex32`, `metal_gpu`, `density_matrix`, `mps`.
    #[serde(default)]
    pub representation: Option<String>,
    /// Requested precision: `f64` or `f32`.
    #[serde(default)]
    pub precision: Option<String>,
    /// Deterministic seed.
    #[serde(default)]
    pub seed: Option<u64>,
    /// Measurement shots (0/None → exact probabilities, not sampled).
    #[serde(default)]
    pub shots: Option<u32>,
    /// Whether to record per-layer state snapshots for the Observatory.
    #[serde(default = "default_true")]
    pub record_layers: bool,
    /// Optional idempotency key — a repeat submit returns the same run.
    #[serde(default)]
    pub idempotency_key: Option<String>,
}

fn default_true() -> bool {
    true
}

/// A gate rendered for the frontend circuit view.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GateView {
    /// Operation name (`H`, `Cx`, `Rzz`, …).
    pub op: String,
    /// Qubit operands.
    pub qubits: Vec<usize>,
    /// Scalar parameters (radians), if any.
    #[serde(default)]
    pub params: Vec<f64>,
}

/// A circuit rendered for the frontend (the ACTUAL executed circuit).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CircuitView {
    /// Qubit count.
    pub n_qubits: usize,
    /// Gate sequence.
    pub gates: Vec<GateView>,
}

/// A recorded quantum-state snapshot (a layer of the Observatory timeline).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayerView {
    /// Timeline index.
    pub index: usize,
    /// Human label, e.g. `after H[0]`.
    pub label: String,
    /// Complex amplitudes as `[re, im]`. Full vector for small states; only the
    /// retained top-K entries (aligned with `basis_indices`) when truncated.
    pub amplitudes: Vec<[f64; 2]>,
    /// Per-basis probabilities (full, or top-K retained when truncated).
    pub probabilities: Vec<f64>,
    /// Per-basis phases (radians) (full, or top-K retained when truncated).
    pub phases: Vec<f64>,
    /// Bipartite entanglement entropy (qubit 0 vs rest), in bits.
    pub entanglement_entropy: f64,
    /// True if any basis state was omitted (large state → top-K retained only).
    pub truncated: bool,
    /// Global basis index of each retained state (same order as `amplitudes`).
    /// Present ONLY in top-K mode; omitted for full states.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub basis_indices: Option<Vec<usize>>,
    /// Probability mass dropped by top-K retention (`1 - Σ retained`). Present
    /// ONLY in top-K mode; omitted for full states.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub omitted_probability_mass: Option<f64>,
}

/// The final state (same shape as a layer without the label).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StateView {
    /// Complex amplitudes as `[re, im]`. Full vector for small states; only the
    /// retained top-K entries (aligned with `basis_indices`) when truncated.
    pub amplitudes: Vec<[f64; 2]>,
    /// Per-basis probabilities (full, or top-K retained when truncated).
    pub probabilities: Vec<f64>,
    /// Per-basis phases (radians) (full, or top-K retained when truncated).
    pub phases: Vec<f64>,
    /// True if any basis state was omitted (large state → top-K retained only).
    pub truncated: bool,
    /// Global basis index of each retained state (same order as `amplitudes`).
    /// Present ONLY in top-K mode; omitted for full states.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub basis_indices: Option<Vec<usize>>,
    /// Probability mass dropped by top-K retention (`1 - Σ retained`). Present
    /// ONLY in top-K mode; omitted for full states.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub omitted_probability_mass: Option<f64>,
}

/// How the reported state was represented on the wire (M10 resource-aware
/// rendering). `mode` is `full` (all basis states), `top_k` (only the highest
/// probability states retained), or `omitted` (no states retained).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RepresentationDetail {
    /// Representation mode: `full` | `top_k` | `omitted`.
    pub mode: String,
    /// Number of basis states actually reported.
    pub kept: usize,
    /// Total number of basis states (`2^n`).
    pub total: usize,
    /// Probability mass covered by the retained states (`Σ retained`).
    pub retained_probability_mass: f64,
    /// Probability mass dropped (`1 - retained_probability_mass`).
    pub omitted_probability_mass: f64,
}

/// Genuine finite-shot measurement sampling of the final state (M10 §13). Present
/// ONLY when the request asked for `shots > 0`; exact-probability runs omit it.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeasurementView {
    /// Shots the client requested.
    pub requested_shots: u32,
    /// Shots actually drawn (may be capped for resource safety).
    pub executed_shots: u32,
    /// Basis-label → observed count. Labels are high-qubit-first bitstrings
    /// (e.g. `"101"`), matching the little-endian amplitude index (bit k = qubit k).
    pub counts: std::collections::BTreeMap<String, u64>,
    /// Basis-label → observed frequency (`count / executed_shots`).
    pub frequencies: std::collections::BTreeMap<String, f64>,
    /// Measurement basis (`computational`).
    pub basis: String,
    /// The actual RNG seed used (recorded for reproducibility).
    pub seed: u64,
    /// `max_i sqrt(p_i (1 - p_i) / shots)` — standard error of the frequency estimate.
    pub sampling_uncertainty: f64,
    /// `0.5 · Σ_i |freq_i − p_exact_i|` — total-variation distance to the exact distribution.
    pub max_total_variation_vs_exact: f64,
}

/// Numerical verification of a run (M10 §12). Internal (ATLAS) verification —
/// explicitly NOT independent STRIX verification.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerificationView {
    /// Reference/evaluation method.
    pub method: String,
    /// The independent reference compared against.
    pub reference: String,
    /// Measured numerical error vs the reference.
    pub error: f64,
    /// Verdict label (from the `atlas-verify` taxonomy).
    pub verdict: String,
    /// Evaluator ("atlas_local_harness"); never "strix" unless independently done.
    pub evaluator: String,
    /// Notes / honest limitations.
    pub notes: String,
}

/// The full result of a completed run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunResult {
    /// Qubit count (0 for non-circuit optimization workloads).
    pub n_qubits: usize,
    /// The actual executed circuit (empty for non-circuit workloads).
    pub circuit: CircuitView,
    /// Backend the client requested.
    pub requested_backend: String,
    /// Backend selected after admission.
    pub selected_backend: String,
    /// Backend that actually executed.
    pub executing_backend: String,
    /// Representation the client requested.
    pub requested_representation: String,
    /// Representation selected after admission.
    pub selected_representation: String,
    /// Representation that actually produced the reported final state.
    pub actual_representation: String,
    /// Numeric precision label of the final state.
    pub precision: String,
    /// Per-layer snapshots (reference f64 statevector; drive the Q-sphere).
    pub layers: Vec<LayerView>,
    /// The final state (empty for non-circuit workloads).
    pub final_state: StateView,
    /// Algorithm observables / reconstructed solution (free-form).
    pub observables: serde_json::Value,
    /// Numerical verification.
    pub verification: VerificationView,
    /// External execution cost — always 0.0 (zero-cost policy).
    pub cost_usd: f64,
    /// SHA-256 content hash of the persisted evidence package.
    pub evidence_hash: String,
    /// Honest provenance of the reported probabilities/state.
    pub provenance: String,
    /// Finite-shot measurement sampling, present ONLY when `shots > 0` was
    /// requested. Exact-probability runs omit this (analytic behavior unchanged).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measurement: Option<MeasurementView>,
    /// How the reported state was represented (full / top-K / omitted). Present
    /// for circuit experiments; omitted for non-circuit optimization workloads.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub representation_detail: Option<RepresentationDetail>,
}

/// A durable run record (persisted lifecycle + result).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunRecord {
    /// Unique run id.
    pub run_id: String,
    /// Run kind: `experiment` or `optimization`.
    pub kind: String,
    /// Current lifecycle status.
    pub status: RunStatus,
    /// The original request (free-form; an `ExperimentRequest` or
    /// `OptimizationRequest`).
    pub request: serde_json::Value,
    /// Creation timestamp (unix ms).
    pub created_ms: u64,
    /// Last-update timestamp (unix ms).
    pub updated_ms: u64,
    /// Execution start (unix ms), if started.
    pub started_ms: Option<u64>,
    /// Completion (unix ms), if terminal.
    pub completed_ms: Option<u64>,
    /// Structured error, if failed/rejected.
    pub error: Option<ApiError>,
    /// The result, if completed.
    pub result: Option<RunResult>,
}

/// A real-time lifecycle/telemetry event (M10 §7). Bounded payloads only —
/// large artifacts are retrieved via the REST run record.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Event {
    /// Monotonic per-run sequence id (for ordering + replay).
    pub seq: u64,
    /// Run correlation id.
    pub run_id: String,
    /// Timestamp (unix ms).
    pub ts_ms: u64,
    /// Schema version.
    pub schema: String,
    /// Event kind: `status`, `layer`, `trajectory`, `verification`, `evidence`,
    /// `log`, `error`, `completed`.
    pub kind: String,
    /// Bounded JSON payload.
    pub payload: serde_json::Value,
}
