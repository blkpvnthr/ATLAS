//! Backend registry and deterministic autonomous selection.
//!
//! The registry records which backends are operational (native Rust is always
//! available; framework backends are discovered via the bridge capability
//! probe). [`select`] applies a deterministic policy over execution
//! requirements — it does **not** hard-code the Rust simulator as the universal
//! primary; external frameworks are preferred when available, with Rust as the
//! guaranteed fallback and independent reference.

use serde::{Deserialize, Serialize};

/// A registered backend.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackendDescriptor {
    /// Backend id (e.g. `"qiskit.aer"`).
    pub id: String,
    /// Framework (`"rust"`, `"qiskit"`, `"cirq"`, `"pennylane"`).
    pub framework: String,
    /// Whether the backend is currently operational.
    pub available: bool,
    /// Whether it can compute gradients.
    pub supports_gradient: bool,
    /// Whether it is numerically exact (false for e.g. single-precision qsim).
    pub exact: bool,
}

/// The set of operational backends.
#[derive(Debug, Clone, Default)]
pub struct Registry {
    backends: Vec<BackendDescriptor>,
}

impl Registry {
    /// Builds a registry starting with the always-available native backend.
    #[must_use]
    pub fn with_native() -> Self {
        let mut r = Self::default();
        r.backends.push(BackendDescriptor {
            id: "rust.statevector".into(),
            framework: "rust".into(),
            available: true,
            supports_gradient: true,
            exact: true,
        });
        r
    }

    /// Registers (or updates) a backend.
    pub fn register(&mut self, descriptor: BackendDescriptor) {
        if let Some(existing) = self.backends.iter_mut().find(|b| b.id == descriptor.id) {
            *existing = descriptor;
        } else {
            self.backends.push(descriptor);
        }
    }

    /// Ingests the bridge capability JSON, registering operational framework
    /// backends.
    pub fn ingest_capabilities(&mut self, caps: &serde_json::Value) {
        let exact_for = |id: &str| id != "cirq.qsim"; // qsim defaults to single precision
        if let Some(ops) = caps.get("operational_backends").and_then(|v| v.as_object()) {
            for (id, available) in ops {
                let available = available.as_bool().unwrap_or(false);
                let framework = id.split('.').next().unwrap_or("unknown").to_string();
                self.register(BackendDescriptor {
                    id: id.clone(),
                    framework,
                    available,
                    supports_gradient: id.starts_with("pennylane."),
                    exact: exact_for(id),
                });
            }
        }
    }

    /// All registered backends.
    #[must_use]
    pub fn backends(&self) -> &[BackendDescriptor] {
        &self.backends
    }

    /// Available backend ids.
    #[must_use]
    pub fn available_ids(&self) -> Vec<String> {
        self.backends
            .iter()
            .filter(|b| b.available)
            .map(|b| b.id.clone())
            .collect()
    }
}

/// Requirements that drive backend selection.
#[derive(Debug, Clone, Copy, Default)]
pub struct ExecutionRequirements {
    /// Problem size in qubits.
    pub n_qubits: usize,
    /// Whether gradients are required.
    pub needs_gradient: bool,
    /// Whether exact (non-truncated, double-precision) results are required.
    pub needs_exact: bool,
}

/// A deterministic selection policy: an ordered priority of backend ids.
#[derive(Debug, Clone)]
pub struct SelectionPolicy {
    /// Priority order (highest first). External frameworks precede the native
    /// fallback so Rust is not the hard-coded universal primary.
    pub priority: Vec<String>,
    /// Priority order when gradients are required.
    pub gradient_priority: Vec<String>,
}

impl Default for SelectionPolicy {
    fn default() -> Self {
        Self {
            priority: vec![
                "qiskit.aer".into(),
                "cirq.simulator".into(),
                "pennylane.default_qubit".into(),
                "pennylane.lightning_qubit".into(),
                "cirq.qsim".into(),
                "rust.statevector".into(),
            ],
            gradient_priority: vec![
                "pennylane.lightning_qubit".into(),
                "pennylane.default_qubit".into(),
                "rust.statevector".into(),
            ],
        }
    }
}

/// The result of a selection: the chosen backend id and a rationale.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Selection {
    /// Chosen backend id.
    pub backend_id: String,
    /// Deterministic rationale (for telemetry/provenance).
    pub rationale: String,
}

/// Selects a backend deterministically from the registry under the policy.
///
/// Returns `None` only if no registered backend is available (should not happen
/// since native Rust is always available).
#[must_use]
pub fn select(
    registry: &Registry,
    policy: &SelectionPolicy,
    req: &ExecutionRequirements,
) -> Option<Selection> {
    let order = if req.needs_gradient {
        &policy.gradient_priority
    } else {
        &policy.priority
    };
    for id in order {
        if let Some(b) = registry
            .backends()
            .iter()
            .find(|b| &b.id == id && b.available)
        {
            if req.needs_gradient && !b.supports_gradient {
                continue;
            }
            if req.needs_exact && !b.exact {
                continue;
            }
            let rationale = format!(
                "selected '{}' (framework={}, gradient={}, exact={}) for n_qubits={}, needs_gradient={}, needs_exact={}",
                b.id, b.framework, b.supports_gradient, b.exact, req.n_qubits, req.needs_gradient, req.needs_exact
            );
            return Some(Selection {
                backend_id: b.id.clone(),
                rationale,
            });
        }
    }
    // Fallback: first available backend satisfying hard constraints.
    registry
        .backends()
        .iter()
        .find(|b| {
            b.available
                && (!req.needs_gradient || b.supports_gradient)
                && (!req.needs_exact || b.exact)
        })
        .map(|b| Selection {
            backend_id: b.id.clone(),
            rationale: format!("fallback selection of '{}'", b.id),
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn full_registry() -> Registry {
        let mut r = Registry::with_native();
        for (id, grad, exact) in [
            ("qiskit.aer", false, true),
            ("cirq.simulator", false, true),
            ("cirq.qsim", false, false),
            ("pennylane.default_qubit", true, true),
            ("pennylane.lightning_qubit", true, true),
        ] {
            r.register(BackendDescriptor {
                id: id.into(),
                framework: id.split('.').next().unwrap().into(),
                available: true,
                supports_gradient: grad,
                exact,
            });
        }
        r
    }

    #[test]
    fn selects_external_framework_over_native_for_plain_execution() {
        let r = full_registry();
        let sel = select(
            &r,
            &SelectionPolicy::default(),
            &ExecutionRequirements::default(),
        )
        .unwrap();
        assert_eq!(sel.backend_id, "qiskit.aer", "{}", sel.rationale);
    }

    #[test]
    fn selects_pennylane_when_gradient_required() {
        let r = full_registry();
        let req = ExecutionRequirements {
            needs_gradient: true,
            ..Default::default()
        };
        let sel = select(&r, &SelectionPolicy::default(), &req).unwrap();
        assert!(
            sel.backend_id.starts_with("pennylane."),
            "{}",
            sel.rationale
        );
    }

    #[test]
    fn skips_inexact_backend_when_exactness_required() {
        // Only qsim available (+ native). Require exact → must skip qsim.
        let mut r = Registry::with_native();
        r.register(BackendDescriptor {
            id: "cirq.qsim".into(),
            framework: "cirq".into(),
            available: true,
            supports_gradient: false,
            exact: false,
        });
        let req = ExecutionRequirements {
            needs_exact: true,
            ..Default::default()
        };
        let sel = select(&r, &SelectionPolicy::default(), &req).unwrap();
        assert_eq!(sel.backend_id, "rust.statevector", "{}", sel.rationale);
    }

    #[test]
    fn native_always_available_as_fallback() {
        let r = Registry::with_native();
        let sel = select(
            &r,
            &SelectionPolicy::default(),
            &ExecutionRequirements::default(),
        )
        .unwrap();
        assert_eq!(sel.backend_id, "rust.statevector");
    }
}
