//! # atlas-twin
//!
//! A resource-aware **quantum digital twin** (M3). Before any circuit is
//! simulated, the twin estimates the resources it would consume — dominated by
//! the `2^n · 16`-byte statevector — and decides whether to admit it under a
//! configured memory and qubit budget. This keeps the engine honest about the
//! exponential cost of exact simulation and produces explicit resource-limit
//! decisions that the Observatory surfaces as events.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use atlas_core::{AtlasError, Result};
use atlas_quantum::Circuit;
use serde::{Deserialize, Serialize};

/// Bytes per complex amplitude (two `f64`).
pub const BYTES_PER_AMPLITUDE: u64 = 16;

/// Budget configuration for the digital twin.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct TwinConfig {
    /// Maximum number of qubits permitted.
    pub max_qubits: usize,
    /// Maximum statevector memory in bytes.
    pub memory_budget_bytes: u64,
}

impl Default for TwinConfig {
    fn default() -> Self {
        // 24 qubits → 2^24 · 16 B = 256 MiB. A safe default for a laptop.
        Self {
            max_qubits: 24,
            memory_budget_bytes: 256 * 1024 * 1024,
        }
    }
}

/// A resource estimate for executing a circuit via exact statevector simulation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourceEstimate {
    /// Number of qubits.
    pub n_qubits: usize,
    /// Statevector memory footprint in bytes (`2^n · 16`).
    pub statevector_bytes: u64,
    /// Total gate count.
    pub gate_count: usize,
    /// Circuit depth estimate.
    pub depth: usize,
}

/// The twin's admission decision.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ResourceDecision {
    /// The circuit fits within budget.
    Admit(ResourceEstimate),
    /// The circuit exceeds budget; `reason` explains which limit.
    Reject {
        /// The estimate that was rejected.
        estimate: ResourceEstimate,
        /// Human-readable rejection reason.
        reason: String,
    },
}

/// The resource-aware quantum digital twin.
#[derive(Debug, Clone, Copy)]
pub struct QuantumDigitalTwin {
    config: TwinConfig,
}

impl QuantumDigitalTwin {
    /// Creates a twin with the given budget.
    #[must_use]
    pub fn new(config: TwinConfig) -> Self {
        Self { config }
    }

    /// The configured budget.
    #[must_use]
    pub fn config(&self) -> TwinConfig {
        self.config
    }

    /// Statevector memory in bytes for `n` qubits. Saturates (rather than
    /// overflowing) for very large `n` so comparisons against the budget remain
    /// meaningful.
    #[must_use]
    pub fn statevector_bytes(n: usize) -> u64 {
        if n >= 60 {
            u64::MAX
        } else {
            (1u64 << n).saturating_mul(BYTES_PER_AMPLITUDE)
        }
    }

    /// Estimates resources for a circuit without admission checking.
    #[must_use]
    pub fn estimate(&self, circuit: &Circuit) -> ResourceEstimate {
        ResourceEstimate {
            n_qubits: circuit.n_qubits,
            statevector_bytes: Self::statevector_bytes(circuit.n_qubits),
            gate_count: circuit.len(),
            depth: circuit.depth(),
        }
    }

    /// Returns an admission decision for a circuit.
    #[must_use]
    pub fn evaluate(&self, circuit: &Circuit) -> ResourceDecision {
        let estimate = self.estimate(circuit);
        if estimate.n_qubits > self.config.max_qubits {
            return ResourceDecision::Reject {
                estimate,
                reason: format!(
                    "qubit count {} exceeds max_qubits {}",
                    estimate.n_qubits, self.config.max_qubits
                ),
            };
        }
        if estimate.statevector_bytes > self.config.memory_budget_bytes {
            return ResourceDecision::Reject {
                estimate,
                reason: format!(
                    "statevector {} bytes exceeds budget {} bytes",
                    estimate.statevector_bytes, self.config.memory_budget_bytes
                ),
            };
        }
        ResourceDecision::Admit(estimate)
    }

    /// Admits a circuit, returning its estimate or an error if over budget.
    ///
    /// # Errors
    /// [`AtlasError::ResourceLimitExceeded`] if the circuit exceeds the budget.
    pub fn admit(&self, circuit: &Circuit) -> Result<ResourceEstimate> {
        match self.evaluate(circuit) {
            ResourceDecision::Admit(e) => Ok(e),
            ResourceDecision::Reject { estimate, reason } => {
                Err(AtlasError::ResourceLimitExceeded {
                    resource: reason,
                    required: estimate.statevector_bytes,
                    budget: self.config.memory_budget_bytes,
                })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use atlas_quantum::Gate;

    #[test]
    fn statevector_bytes_scaling() {
        assert_eq!(QuantumDigitalTwin::statevector_bytes(0), 16);
        assert_eq!(QuantumDigitalTwin::statevector_bytes(1), 32);
        assert_eq!(QuantumDigitalTwin::statevector_bytes(10), 1024 * 16);
        assert_eq!(QuantumDigitalTwin::statevector_bytes(20), (1 << 20) * 16);
    }

    #[test]
    fn admits_small_circuit() {
        let twin = QuantumDigitalTwin::new(TwinConfig::default());
        let mut c = Circuit::new(3);
        c.push(Gate::H { q: 0 }).unwrap();
        let est = twin.admit(&c).unwrap();
        assert_eq!(est.n_qubits, 3);
        assert_eq!(est.gate_count, 1);
    }

    #[test]
    fn rejects_on_qubit_limit() {
        let twin = QuantumDigitalTwin::new(TwinConfig {
            max_qubits: 2,
            memory_budget_bytes: u64::MAX,
        });
        let c = Circuit::new(5);
        let decision = twin.evaluate(&c);
        assert!(matches!(decision, ResourceDecision::Reject { .. }));
        assert!(twin.admit(&c).is_err());
    }

    #[test]
    fn rejects_on_memory_budget() {
        // Budget for only 4 qubits (2^4 * 16 = 256 bytes); request 10 qubits.
        let twin = QuantumDigitalTwin::new(TwinConfig {
            max_qubits: 64,
            memory_budget_bytes: 256,
        });
        let c = Circuit::new(10);
        match twin.evaluate(&c) {
            ResourceDecision::Reject { reason, .. } => assert!(reason.contains("statevector")),
            _ => panic!("expected rejection"),
        }
    }
}
