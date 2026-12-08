//! M8.6 / M8.7 — Simulation-representation registry, selection, and admission.
//!
//! Selects a simulation representation under hard memory/accuracy constraints
//! and estimates per-representation memory. Representations: exact statevector
//! (double-precision reference), bounded density matrix (noise), MPS
//! (SCAFFOLDED — bounded by bond dimension), and sampled/reduced (partial info).
//! **Never silently reduces scientific accuracy** to fit memory — an infeasible
//! exact request is rejected rather than degraded unless degradation is allowed.

use serde::{Deserialize, Serialize};

/// A simulation representation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Representation {
    /// Exact `2^n` statevector (double precision) — the reference.
    ExactStatevector,
    /// Dense `4^n` density matrix (noisy systems, small n).
    DensityMatrix,
    /// Matrix product state (bounded bond dimension) — SCAFFOLDED.
    MatrixProductState,
    /// Sampled / reduced representation (partial information).
    Sampled,
}

impl Representation {
    /// Whether this representation provides the full pure state.
    #[must_use]
    pub fn provides_full_state(self) -> bool {
        matches!(self, Representation::ExactStatevector)
    }

    /// Whether this representation can model noise/mixed states.
    #[must_use]
    pub fn supports_noise(self) -> bool {
        matches!(
            self,
            Representation::DensityMatrix | Representation::Sampled
        )
    }
}

/// Estimated memory for a representation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryEstimate {
    /// Representation.
    pub representation: Representation,
    /// Estimated bytes.
    pub bytes: u64,
    /// Whether the estimate saturated (too large to represent).
    pub saturated: bool,
}

const BYTES_PER_COMPLEX: u64 = 16;

/// Estimates memory for `representation` on `n` qubits (with optional MPS bond
/// dimension `chi`).
#[must_use]
pub fn estimate_memory(representation: Representation, n: usize, chi: usize) -> MemoryEstimate {
    let pow2 = |e: usize| -> (u64, bool) {
        if e >= 63 {
            (u64::MAX, true)
        } else {
            (1u64 << e, false)
        }
    };
    let (bytes, saturated) = match representation {
        Representation::ExactStatevector => {
            let (amps, sat) = pow2(n);
            (amps.saturating_mul(BYTES_PER_COMPLEX), sat)
        }
        Representation::DensityMatrix => {
            let (amps, sat) = pow2(2 * n);
            (amps.saturating_mul(BYTES_PER_COMPLEX), sat)
        }
        Representation::MatrixProductState => {
            // ~ n · 2 · chi² complex numbers.
            let per = (chi as u64).saturating_mul(chi as u64).saturating_mul(2);
            (
                per.saturating_mul(n as u64)
                    .saturating_mul(BYTES_PER_COMPLEX),
                false,
            )
        }
        Representation::Sampled => {
            // Bounded summary (measurement distribution ~ 2^n counts, capped).
            let (amps, sat) = pow2(n.min(20));
            (amps.saturating_mul(8), sat)
        }
    };
    MemoryEstimate {
        representation,
        bytes,
        saturated,
    }
}

/// A selection decision.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RepresentationChoice {
    /// Chosen representation (None if none fit the hard constraints).
    pub representation: Option<Representation>,
    /// Memory estimate for the choice.
    pub memory: Option<MemoryEstimate>,
    /// Rationale.
    pub rationale: String,
}

/// Requirements driving representation selection.
#[derive(Debug, Clone, Copy)]
pub struct RepresentationRequirements {
    /// Qubit count.
    pub n_qubits: usize,
    /// Whether noise/mixed-state modeling is required.
    pub needs_noise: bool,
    /// Whether the full pure state is required.
    pub needs_full_state: bool,
    /// Memory budget (bytes).
    pub memory_budget: u64,
    /// Whether accuracy-reducing degradation is permitted.
    pub allow_degradation: bool,
}

/// Admits a representation under a memory budget.
///
/// # Errors
/// Returns `Err(reason)` if the representation exceeds the budget.
pub fn admit(
    representation: Representation,
    n: usize,
    chi: usize,
    budget: u64,
) -> Result<MemoryEstimate, String> {
    let est = estimate_memory(representation, n, chi);
    if est.saturated || est.bytes > budget {
        Err(format!(
            "{:?} needs {} bytes (> budget {}) for n={n}",
            representation, est.bytes, budget
        ))
    } else {
        Ok(est)
    }
}

/// Selects a representation. Hard constraints (noise/full-state/memory) are
/// applied before preference. Accuracy is never silently reduced.
#[must_use]
pub fn select_representation(req: &RepresentationRequirements) -> RepresentationChoice {
    // Noise required → density matrix if it fits; else sampled only if
    // degradation allowed (loses full-state accuracy).
    if req.needs_noise {
        if let Ok(est) = admit(
            Representation::DensityMatrix,
            req.n_qubits,
            0,
            req.memory_budget,
        ) {
            return RepresentationChoice {
                representation: Some(Representation::DensityMatrix),
                memory: Some(est),
                rationale: format!(
                    "noise required → density matrix ({} B) within budget",
                    est.bytes
                ),
            };
        }
        if req.allow_degradation {
            let est = estimate_memory(Representation::Sampled, req.n_qubits, 0);
            return RepresentationChoice {
                representation: Some(Representation::Sampled),
                memory: Some(est),
                rationale: "noise required but density matrix over budget → sampled (degraded, partial info; degradation permitted)".into(),
            };
        }
        return RepresentationChoice {
            representation: None,
            memory: None,
            rationale: "noise required but density matrix exceeds budget and degradation not permitted (accuracy not silently reduced)".into(),
        };
    }

    // Exact pure state: statevector if it fits.
    if let Ok(est) = admit(
        Representation::ExactStatevector,
        req.n_qubits,
        0,
        req.memory_budget,
    ) {
        return RepresentationChoice {
            representation: Some(Representation::ExactStatevector),
            memory: Some(est),
            rationale: format!("exact statevector ({} B) within budget", est.bytes),
        };
    }

    // Statevector over budget. If the full state is not strictly required and
    // degradation is allowed, offer a sampled representation (MPS is SCAFFOLDED
    // and not selected operationally).
    if !req.needs_full_state && req.allow_degradation {
        let est = estimate_memory(Representation::Sampled, req.n_qubits, 0);
        return RepresentationChoice {
            representation: Some(Representation::Sampled),
            memory: Some(est),
            rationale: "statevector over budget; full state not required and degradation permitted → sampled".into(),
        };
    }

    RepresentationChoice {
        representation: None,
        memory: None,
        rationale: format!(
            "no representation fits budget {} for n={} without reducing required accuracy",
            req.memory_budget, req.n_qubits
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn req(
        n: usize,
        noise: bool,
        full: bool,
        budget: u64,
        degrade: bool,
    ) -> RepresentationRequirements {
        RepresentationRequirements {
            n_qubits: n,
            needs_noise: noise,
            needs_full_state: full,
            memory_budget: budget,
            allow_degradation: degrade,
        }
    }

    #[test]
    fn density_matrix_memory_is_squared() {
        let sv = estimate_memory(Representation::ExactStatevector, 10, 0);
        let dm = estimate_memory(Representation::DensityMatrix, 10, 0);
        assert_eq!(sv.bytes, (1u64 << 10) * 16);
        assert_eq!(dm.bytes, (1u64 << 20) * 16);
    }

    #[test]
    fn noise_selects_density_matrix_when_it_fits() {
        let c = select_representation(&req(4, true, false, u64::MAX, false));
        assert_eq!(c.representation, Some(Representation::DensityMatrix));
    }

    #[test]
    fn exact_request_rejected_when_over_budget_and_no_degradation() {
        // 30-qubit statevector = 16 GiB; tiny budget; full state required.
        let c = select_representation(&req(30, false, true, 1024, false));
        assert!(c.representation.is_none(), "{}", c.rationale);
    }

    #[test]
    fn accuracy_not_silently_reduced_for_noise() {
        // Noise required, density matrix over budget, degradation NOT allowed.
        let c = select_representation(&req(20, true, false, 1024, false));
        assert!(c.representation.is_none());
        assert!(c.rationale.contains("not silently"));
    }

    #[test]
    fn admit_rejects_oversized() {
        assert!(admit(Representation::ExactStatevector, 40, 0, 256 * 1024 * 1024).is_err());
        assert!(admit(Representation::ExactStatevector, 10, 0, u64::MAX).is_ok());
    }
}
