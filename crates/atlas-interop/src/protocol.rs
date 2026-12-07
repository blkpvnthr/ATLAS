//! The canonical execution request/response contract (interoperability v1).
//!
//! These serde types serialize to exactly the JSON the Python worker
//! (`atlas_bridge.worker`) consumes and produces. The circuit is the canonical
//! ATLAS IR (`atlas_quantum::Circuit`), so there is a single circuit
//! representation shared across Rust and every framework.

use atlas_opt::Ising;
use atlas_quantum::Circuit;
use serde::{Deserialize, Serialize};

/// Interop contract version. Must match `atlas_bridge.CONTRACT_VERSION`.
pub const CONTRACT_VERSION: u32 = 1;

/// The kind of execution being requested.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RequestKind {
    /// Return the full statevector (canonical little-endian ordering).
    Statevector,
    /// Return the Hamiltonian expectation value (and probabilities).
    Expectation,
    /// Return measurement samples.
    Sample,
    /// Return a QAOA objective and its gradient (PennyLane only).
    QaoaGradient,
    /// Probe installed frameworks/devices/backends.
    Capabilities,
}

/// Ising Hamiltonian payload (`J` as an explicit `(i, j, value)` list for JSON).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IsingPayload {
    /// Number of spins/qubits.
    pub n: usize,
    /// Local fields.
    pub h: Vec<f64>,
    /// Couplings as `(i, j, value)` triples with `i < j`.
    #[serde(rename = "J")]
    pub j: Vec<(usize, usize, f64)>,
    /// Constant offset.
    pub offset: f64,
}

impl From<&Ising> for IsingPayload {
    fn from(ising: &Ising) -> Self {
        Self {
            n: ising.n,
            h: ising.h.clone(),
            j: ising.j.iter().map(|(&(i, k), &v)| (i, k, v)).collect(),
            offset: ising.offset,
        }
    }
}

/// QAOA angle parameters for a gradient request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QaoaParams {
    /// Cost angles.
    pub gammas: Vec<f64>,
    /// Mixer angles.
    pub betas: Vec<f64>,
}

/// A full execution request.
#[derive(Debug, Clone, Serialize)]
pub struct ExecutionRequest {
    /// Contract version.
    pub contract_version: u32,
    /// Target backend id (e.g. `"qiskit.aer"`).
    pub backend_id: String,
    /// Request kind.
    pub request: RequestKind,
    /// Canonical circuit (optional for `qaoa_gradient` / `capabilities`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub circuit: Option<Circuit>,
    /// Hamiltonian (for expectation/gradient).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hamiltonian: Option<IsingPayload>,
    /// QAOA parameters (for gradient).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parameters: Option<QaoaParams>,
    /// Differentiation method (for gradient).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub diff_method: Option<String>,
    /// Shot count (for sampling).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shots: Option<usize>,
    /// Qubit budget enforced by the adapter.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_qubits: Option<usize>,
}

impl ExecutionRequest {
    /// Builds a statevector request.
    #[must_use]
    pub fn statevector(backend_id: &str, circuit: Circuit, hamiltonian: Option<&Ising>) -> Self {
        Self {
            contract_version: CONTRACT_VERSION,
            backend_id: backend_id.to_string(),
            request: RequestKind::Statevector,
            circuit: Some(circuit),
            hamiltonian: hamiltonian.map(IsingPayload::from),
            parameters: None,
            diff_method: None,
            shots: None,
            max_qubits: None,
        }
    }

    /// Builds a QAOA gradient request.
    #[must_use]
    pub fn qaoa_gradient(
        backend_id: &str,
        ising: &Ising,
        gammas: Vec<f64>,
        betas: Vec<f64>,
        diff_method: &str,
    ) -> Self {
        Self {
            contract_version: CONTRACT_VERSION,
            backend_id: backend_id.to_string(),
            request: RequestKind::QaoaGradient,
            circuit: None,
            hamiltonian: Some(IsingPayload::from(ising)),
            parameters: Some(QaoaParams { gammas, betas }),
            diff_method: Some(diff_method.to_string()),
            shots: None,
            max_qubits: None,
        }
    }

    /// Builds a capabilities-probe request.
    #[must_use]
    pub fn capabilities() -> Self {
        Self {
            contract_version: CONTRACT_VERSION,
            backend_id: String::new(),
            request: RequestKind::Capabilities,
            circuit: None,
            hamiltonian: None,
            parameters: None,
            diff_method: None,
            shots: None,
            max_qubits: None,
        }
    }
}

/// Provenance returned by an adapter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Provenance {
    /// Simulated vs physical.
    pub simulated: bool,
    /// Physical hardware execution.
    pub physical: bool,
    /// Representation (e.g. `"statevector"`).
    pub representation: String,
    /// Numeric precision (e.g. `"complex128"`).
    pub precision: String,
    /// Whether the result is exact.
    pub exact: bool,
    /// Device label.
    #[serde(default)]
    pub device: String,
    /// Differentiation method, if applicable.
    #[serde(default)]
    pub diff_method: Option<String>,
}

/// Parallel real/imag statevector payload.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StatevectorPayload {
    /// Real parts.
    pub real: Vec<f64>,
    /// Imaginary parts.
    pub imag: Vec<f64>,
}

/// Structured error payload.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ErrorPayload {
    /// Error code (e.g. `"resource_limit"`).
    pub code: String,
    /// Human-readable message.
    pub message: String,
}

/// A full execution response.
#[derive(Debug, Clone, Deserialize)]
pub struct ExecutionResponse {
    /// Whether execution succeeded.
    pub ok: bool,
    /// Backend id.
    #[serde(default)]
    pub backend_id: String,
    /// Framework name.
    #[serde(default)]
    pub framework: Option<String>,
    /// Framework version.
    #[serde(default)]
    pub framework_version: Option<String>,
    /// Provenance (present on success).
    #[serde(default)]
    pub provenance: Option<Provenance>,
    /// Statevector (present for statevector requests).
    #[serde(default)]
    pub statevector: Option<StatevectorPayload>,
    /// Probabilities.
    #[serde(default)]
    pub probabilities: Option<Vec<f64>>,
    /// Expectation value.
    #[serde(default)]
    pub expectation: Option<f64>,
    /// Gradient.
    #[serde(default)]
    pub gradient: Option<Vec<f64>>,
    /// Error (present on failure).
    #[serde(default)]
    pub error: Option<ErrorPayload>,
}
