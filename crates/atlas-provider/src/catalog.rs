//! §3, §4, §6 — Provider availability classification.
//!
//! Enumerates quantum execution providers with their cost class, execution kind,
//! and availability. Local open-source simulators are prioritized and available
//! at $0; billable providers (Amazon Braket, D-Wave Leap) are **disabled**;
//! physical IBM/Google hardware is available only through confirmed free
//! allocations and is disabled by default. ATLAS remains fully operational with
//! only the local providers.

use serde::{Deserialize, Serialize};

use crate::policy::{CostClass, CostPolicy, ExecutionCost, ExecutionKind};

/// A quantum execution provider.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Provider {
    /// Backend id (matches the canonical execution interface where applicable).
    pub id: String,
    /// Human-readable name.
    pub name: String,
    /// Cost class.
    pub cost_class: CostClass,
    /// Execution kind.
    pub execution_kind: ExecutionKind,
    /// Whether ATLAS will use it by default.
    pub enabled: bool,
    /// Status / rationale.
    pub status: String,
}

impl Provider {
    /// The cost descriptor ATLAS would present to the policy for this provider.
    #[must_use]
    pub fn cost(&self) -> ExecutionCost {
        let estimated_usd = match self.cost_class {
            CostClass::LocalFree | CostClass::ConfirmedFreeAllocation => Some(0.0),
            // Billable providers have no established zero cost here.
            CostClass::Billable | CostClass::Unknown => None,
        };
        ExecutionCost {
            class: self.cost_class,
            estimated_usd,
            kind: self.execution_kind,
            local: matches!(self.cost_class, CostClass::LocalFree),
        }
    }
}

/// The standard ATLAS provider catalog.
#[must_use]
pub fn standard_catalog() -> Vec<Provider> {
    let local = |id: &str, name: &str| Provider {
        id: id.into(),
        name: name.into(),
        cost_class: CostClass::LocalFree,
        execution_kind: ExecutionKind::Simulation,
        enabled: true,
        status: "local open-source simulator — $0, enabled".into(),
    };
    vec![
        local("rust.statevector", "ATLAS native Rust statevector"),
        local("qiskit.aer", "IBM Qiskit Aer (local)"),
        local("cirq.simulator", "Google Cirq Simulator (local)"),
        local("cirq.qsim", "Google qsim (local)"),
        local("pennylane.default_qubit", "PennyLane default.qubit (local)"),
        local("pennylane.lightning_qubit", "PennyLane Lightning CPU (local)"),
        Provider {
            id: "ibm.hardware".into(),
            name: "IBM Quantum hardware".into(),
            cost_class: CostClass::ConfirmedFreeAllocation,
            execution_kind: ExecutionKind::Physical,
            enabled: false,
            status: "physical; permitted only via a confirmed free allocation AND explicit authorization — disabled by default".into(),
        },
        Provider {
            id: "google.hardware".into(),
            name: "Google Quantum hardware".into(),
            cost_class: CostClass::ConfirmedFreeAllocation,
            execution_kind: ExecutionKind::Physical,
            enabled: false,
            status: "physical; only if free research access is granted — disabled by default".into(),
        },
        Provider {
            id: "amazon.braket".into(),
            name: "Amazon Braket".into(),
            cost_class: CostClass::Billable,
            execution_kind: ExecutionKind::CloudSimulation,
            enabled: false,
            status: "billable provider — DISABLED (zero-cost policy)".into(),
        },
        Provider {
            id: "dwave.leap".into(),
            name: "D-Wave Leap".into(),
            cost_class: CostClass::Billable,
            execution_kind: ExecutionKind::Physical,
            enabled: false,
            status: "billable quantum annealing — DISABLED. (D-Wave Ocean may be used locally as an optional open-source dependency; not required, not integrated.)".into(),
        },
    ]
}

/// Returns the ids of providers authorized under `policy` (for zero-cost
/// defaults, these are exactly the local simulators).
#[must_use]
pub fn authorized_providers(catalog: &[Provider], policy: &CostPolicy) -> Vec<String> {
    catalog
        .iter()
        .filter(|p| p.enabled && policy.is_authorized(&p.cost()))
        .map(|p| p.id.clone())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_policy_authorizes_exactly_the_local_simulators() {
        let cat = standard_catalog();
        let authorized = authorized_providers(&cat, &CostPolicy::default());
        assert_eq!(
            authorized.len(),
            6,
            "expected 6 local simulators, got {authorized:?}"
        );
        assert!(authorized.iter().all(|id| {
            matches!(
                id.as_str(),
                "rust.statevector"
                    | "qiskit.aer"
                    | "cirq.simulator"
                    | "cirq.qsim"
                    | "pennylane.default_qubit"
                    | "pennylane.lightning_qubit"
            )
        }));
    }

    #[test]
    fn billable_providers_are_disabled() {
        let cat = standard_catalog();
        for id in ["amazon.braket", "dwave.leap"] {
            let p = cat.iter().find(|p| p.id == id).unwrap();
            assert!(!p.enabled, "{id} must be disabled");
            assert_eq!(p.cost_class, CostClass::Billable);
            assert!(!CostPolicy::default().is_authorized(&p.cost()));
        }
    }

    #[test]
    fn physical_hardware_disabled_by_default() {
        let cat = standard_catalog();
        for id in ["ibm.hardware", "google.hardware"] {
            let p = cat.iter().find(|p| p.id == id).unwrap();
            assert!(!p.enabled);
            assert_eq!(p.execution_kind, ExecutionKind::Physical);
            // Even though cost is a confirmed-free 0.0, physical is disabled.
            assert!(!CostPolicy::default().is_authorized(&p.cost()));
        }
    }

    #[test]
    fn atlas_operational_without_any_billable_or_physical_provider() {
        // The authorized set is non-empty with only local providers → ATLAS runs.
        let authorized = authorized_providers(&standard_catalog(), &CostPolicy::default());
        assert!(!authorized.is_empty());
        assert!(authorized.contains(&"rust.statevector".to_string()));
    }
}
