//! §6 — Provider-independent hardware-readiness execution contracts.
//!
//! These contracts prepare ATLAS for (optional, authorization-gated) physical
//! hardware without requiring it: capability discovery, hardware-aware resource
//! estimation, a measurement-based execution request, and the authorization gate
//! that routes every request through the [`CostPolicy`]. Validated locally with
//! simulator fixtures; **physical execution is never classified verified without
//! genuine authorized hardware results** (there are none here).

use atlas_quantum::Circuit;
use serde::{Deserialize, Serialize};

use crate::catalog::Provider;
use crate::policy::{CostPolicy, PolicyRejection};

/// A backend's (declared, fixture-level) hardware capability profile.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HardwareCapability {
    /// Backend id.
    pub backend_id: String,
    /// Maximum qubits supported (simulator fixtures expose a practical cap).
    pub max_qubits: usize,
    /// Native gate set names.
    pub native_gates: Vec<String>,
    /// Supports mid-circuit measurement.
    pub supports_mid_measurement: bool,
    /// Supports noisy execution.
    pub supports_noise: bool,
    /// Whether this is physical hardware.
    pub physical: bool,
}

/// Discovers capability profiles for local simulator providers (fixtures).
#[must_use]
pub fn discover_capabilities(providers: &[Provider]) -> Vec<HardwareCapability> {
    providers
        .iter()
        .filter(|p| p.enabled)
        .map(|p| HardwareCapability {
            backend_id: p.id.clone(),
            // Practical statevector cap for a laptop (2^26 * 16B = 1 GiB).
            max_qubits: 26,
            native_gates: ["h", "x", "y", "z", "rx", "ry", "rz", "cx", "cz", "cp"]
                .iter()
                .map(|s| s.to_string())
                .collect(),
            supports_mid_measurement: p.id == "rust.statevector",
            supports_noise: p.id == "rust.statevector" || p.id.starts_with("pennylane."),
            physical: false,
        })
        .collect()
}

/// Hardware-aware resource estimate for a circuit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CircuitResourceEstimate {
    /// Qubit count.
    pub qubits: usize,
    /// Gate count.
    pub gate_count: usize,
    /// Two-qubit gate count (dominant hardware error source).
    pub two_qubit_gates: usize,
    /// Circuit depth.
    pub depth: usize,
}

/// Estimates circuit resources (provider-independent).
#[must_use]
pub fn estimate_circuit(circuit: &Circuit) -> CircuitResourceEstimate {
    CircuitResourceEstimate {
        qubits: circuit.n_qubits,
        gate_count: circuit.len(),
        two_qubit_gates: circuit
            .gates
            .iter()
            .filter(|g| g.qubits().len() == 2)
            .count(),
        depth: circuit.depth(),
    }
}

/// A measurement-based execution request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MeasurementRequest {
    /// Number of shots (0 = exact/analytic expectation).
    pub shots: usize,
    /// Measurement basis label (e.g. `"computational"`).
    pub basis: String,
}

/// Routes a provider execution through the policy gate (the single authorization
/// point every execution must pass). Returns the provider id on success.
///
/// # Errors
/// A [`PolicyRejection`] when the provider is not authorized under `policy`.
pub fn authorize_execution<'a>(
    provider: &'a Provider,
    policy: &CostPolicy,
) -> Result<&'a str, PolicyRejection> {
    // The policy is the single source of truth, giving the accurate reason
    // (physical-disabled / paid-disabled / unestablished-cost).
    policy.authorize(&provider.cost())?;
    Ok(&provider.id)
}

/// A readiness report over the catalog.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReadinessReport {
    /// Authorized backend ids (local simulators under the zero-cost default).
    pub authorized: Vec<String>,
    /// Rejected providers with their rejection reason.
    pub rejected: Vec<(String, String)>,
    /// Discovered capabilities for authorized providers.
    pub capabilities: Vec<HardwareCapability>,
    /// Whether any physical hardware result is classified verified (always false
    /// without genuine authorized hardware runs).
    pub physical_verified: bool,
}

/// Builds a hardware-readiness report under the given policy.
#[must_use]
pub fn readiness(providers: &[Provider], policy: &CostPolicy) -> ReadinessReport {
    let mut authorized = Vec::new();
    let mut rejected = Vec::new();
    for p in providers {
        match authorize_execution(p, policy) {
            Ok(id) => authorized.push(id.to_string()),
            Err(r) => rejected.push((p.id.clone(), r.to_string())),
        }
    }
    let authorized_providers: Vec<Provider> = providers
        .iter()
        .filter(|p| authorized.contains(&p.id))
        .cloned()
        .collect();
    ReadinessReport {
        capabilities: discover_capabilities(&authorized_providers),
        authorized,
        rejected,
        physical_verified: false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::standard_catalog;
    use atlas_quantum::Gate;

    #[test]
    fn estimate_counts_two_qubit_gates() {
        let mut c = Circuit::new(2);
        c.push(Gate::H { q: 0 }).unwrap();
        c.push(Gate::Cx {
            control: 0,
            target: 1,
        })
        .unwrap();
        c.push(Gate::Rzz {
            q0: 0,
            q1: 1,
            theta: 0.5,
        })
        .unwrap();
        let e = estimate_circuit(&c);
        assert_eq!(e.qubits, 2);
        assert_eq!(e.gate_count, 3);
        assert_eq!(e.two_qubit_gates, 2);
    }

    #[test]
    fn readiness_authorizes_only_local_and_never_verifies_physical() {
        let r = readiness(&standard_catalog(), &CostPolicy::default());
        assert_eq!(r.authorized.len(), 6);
        assert!(
            !r.physical_verified,
            "no physical result may be classified verified"
        );
        // Billable + physical providers appear in the rejected list with reasons.
        assert!(r.rejected.iter().any(|(id, _)| id == "amazon.braket"));
        assert!(r.rejected.iter().any(|(id, _)| id == "dwave.leap"));
        assert!(r.rejected.iter().any(|(id, _)| id == "ibm.hardware"));
    }

    #[test]
    fn capabilities_discovered_for_authorized_only() {
        let r = readiness(&standard_catalog(), &CostPolicy::default());
        assert_eq!(r.capabilities.len(), r.authorized.len());
        assert!(r.capabilities.iter().all(|c| !c.physical));
    }
}
