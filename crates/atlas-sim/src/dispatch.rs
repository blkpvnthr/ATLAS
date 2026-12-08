//! M8.1.3 — Canonical representation execution dispatch.
//!
//! Ensures the **selected representation actually determines the execution
//! path**, recording requested / selected / actual representation, precision,
//! approximation metadata, resource consumption, and any fallback reason — so
//! the earlier "selected-vs-actual" disconnect cannot recur. Admission
//! (resource + precision) is applied before dispatch; accuracy is never silently
//! reduced.

use serde::{Deserialize, Serialize};

use atlas_quantum::{Circuit, StateVector};

use crate::density_matrix::DensityMatrix;
use crate::precision::{admit_precision, validate_complex32, PrecisionContract, PrecisionDecision};
use crate::representation::{admit, Representation};

/// The representation that actually executed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActualRepresentation {
    /// Exact f64 statevector.
    ExactStatevectorF64,
    /// Single-precision statevector (Complex32) on the CPU.
    Complex32,
    /// Single-precision statevector executed on the Apple Metal GPU.
    MetalGpuComplex32,
    /// Density matrix.
    DensityMatrix,
    /// Matrix product state (tensor network) with bounded bond dimension.
    MatrixProductState,
}

/// Record of a dispatched execution (full provenance).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DispatchRecord {
    /// Representation requested by the caller.
    pub requested: Representation,
    /// Representation selected after admission.
    pub selected: Representation,
    /// Representation that actually executed.
    pub actual: ActualRepresentation,
    /// Numeric precision label.
    pub precision: String,
    /// Estimated bytes consumed.
    pub bytes: u64,
    /// Fallback reason, if any (empty = none).
    pub fallback_reason: String,
    /// A result fingerprint: probability of the all-zero basis state.
    pub p_zero: f64,
}

/// Requested execution parameters.
#[derive(Debug, Clone, Copy)]
pub struct DispatchRequest {
    /// Requested representation.
    pub representation: Representation,
    /// Memory budget (bytes).
    pub memory_budget: u64,
    /// Precision contract (for Complex32 requests).
    pub precision: PrecisionContract,
    /// Whether accuracy-reducing fallback is permitted.
    pub allow_fallback: bool,
}

/// Executes `circuit` under `req`, dispatching to the representation that was
/// actually selected (never a silent mismatch).
///
/// # Errors
/// Returns `Err(reason)` if no admissible representation exists and fallback is
/// not permitted (accuracy is not silently reduced).
pub fn execute_with_representation(
    circuit: &Circuit,
    req: &DispatchRequest,
) -> Result<DispatchRecord, String> {
    let n = circuit.n_qubits;
    let requested = req.representation;

    // Resource admission for the requested representation.
    let admit_result = admit(requested, n, 0, req.memory_budget);

    match requested {
        Representation::ExactStatevector => {
            let est = admit_result.map_err(|e| if req.allow_fallback { e.clone() } else { e })?;
            let sv = StateVector::execute(circuit).map_err(|e| e.to_string())?;
            Ok(DispatchRecord {
                requested,
                selected: Representation::ExactStatevector,
                actual: ActualRepresentation::ExactStatevectorF64,
                precision: "complex64".into(),
                bytes: est.bytes,
                fallback_reason: String::new(),
                p_zero: sv.amps[0].norm_sqr(),
            })
        }
        Representation::DensityMatrix => {
            let est = admit_result?;
            let mut rho = DensityMatrix::zero_state(n);
            for g in &circuit.gates {
                rho.apply_unitary(g);
            }
            let dim = rho.dim();
            Ok(DispatchRecord {
                requested,
                selected: Representation::DensityMatrix,
                actual: ActualRepresentation::DensityMatrix,
                precision: "complex64".into(),
                bytes: est.bytes,
                fallback_reason: String::new(),
                p_zero: rho.data[0].re,
                // (ρ_{00} is the |0…0⟩ population)
            })
            .map(|mut r| {
                let _ = dim;
                r.p_zero = r.p_zero.clamp(0.0, 1.0);
                r
            })
        }
        Representation::Sampled => {
            // Requested a reduced representation: run statevector, expose only a
            // sampled fingerprint (we do not claim full-state availability).
            admit_result?;
            let sv = StateVector::execute(circuit).map_err(|e| e.to_string())?;
            Ok(DispatchRecord {
                requested,
                selected: Representation::Sampled,
                actual: ActualRepresentation::ExactStatevectorF64,
                precision: "complex64 (sampled fingerprint)".into(),
                bytes: admit(Representation::Sampled, n, 0, req.memory_budget)
                    .map(|e| e.bytes)
                    .unwrap_or(0),
                fallback_reason: String::new(),
                p_zero: sv.amps[0].norm_sqr(),
            })
        }
        Representation::MatrixProductState => {
            // M9.1 §3.2: operational MPS evolution (validated vs exact statevector).
            // A bounded bond dimension controls truncation; discarded weight is
            // tracked and surfaced (never a silent exactness claim).
            let est = admit_result?;
            let chi_max = 1usize << n.div_ceil(2).min(8); // exact for these sizes
            let mut mps = crate::mps::Mps::new_zero(n);
            mps.apply_circuit(circuit, chi_max, 1e-12)
                .map_err(|e| e.to_string())?;
            let amps = mps.to_statevector();
            let discarded = mps.total_discarded_weight();
            Ok(DispatchRecord {
                requested,
                selected: Representation::MatrixProductState,
                actual: ActualRepresentation::MatrixProductState,
                precision: "complex64 (mps)".into(),
                bytes: est.bytes,
                fallback_reason: if discarded > 1e-12 {
                    format!(
                        "MPS truncation at chi_max={chi_max}: discarded weight {discarded:.3e} (approximation, not exact)"
                    )
                } else {
                    String::new()
                },
                p_zero: amps[0].norm_sqr(),
            })
        }
    }
}

/// Executes with a Complex32 precision request, honoring the precision contract
/// (fallback to f64 when f32 cannot meet the requested accuracy).
///
/// # Errors
/// As [`execute_with_representation`].
pub fn execute_complex32_with_contract(
    circuit: &Circuit,
    req: &DispatchRequest,
) -> Result<DispatchRecord, String> {
    let report = validate_complex32(circuit);
    let est = admit(
        Representation::ExactStatevector,
        circuit.n_qubits,
        0,
        req.memory_budget,
    )?;
    match admit_precision(report, &req.precision) {
        PrecisionDecision::AdmitComplex32(_) => {
            let sv = crate::precision::execute_complex32(circuit);
            Ok(DispatchRecord {
                requested: Representation::ExactStatevector,
                selected: Representation::ExactStatevector,
                actual: ActualRepresentation::Complex32,
                precision: "complex32".into(),
                bytes: est.bytes / 2, // f32 amplitudes are half the width
                fallback_reason: String::new(),
                p_zero: sv[0].norm_sqr() as f64,
            })
        }
        PrecisionDecision::FallbackComplex64 { reason, .. } => {
            if !req.allow_fallback {
                return Err(reason);
            }
            let sv = StateVector::execute(circuit).map_err(|e| e.to_string())?;
            Ok(DispatchRecord {
                requested: Representation::ExactStatevector,
                selected: Representation::ExactStatevector,
                actual: ActualRepresentation::ExactStatevectorF64,
                precision: "complex64".into(),
                bytes: est.bytes,
                fallback_reason: reason,
                p_zero: sv.amps[0].norm_sqr(),
            })
        }
    }
}

/// Executes `circuit` on the Apple Metal GPU in single precision, honoring the
/// precision contract against the Complex64 CPU reference. Falls back to f64 CPU
/// (with a recorded reason, never silently) when f32 cannot meet the contract or
/// when no Metal device is available.
///
/// macOS only — the Metal backend does not exist on other targets.
///
/// # Errors
/// Returns `Err(reason)` when the precision contract is unmet (or no device is
/// present) and fallback is not permitted — accuracy is never silently reduced.
#[cfg(target_os = "macos")]
pub fn execute_metal_gpu_with_contract(
    circuit: &Circuit,
    req: &DispatchRequest,
) -> Result<DispatchRecord, String> {
    use crate::metal_backend::MetalSimulator;
    use crate::precision::report_against_reference;

    let est = admit(
        Representation::ExactStatevector,
        circuit.n_qubits,
        0,
        req.memory_budget,
    )?;

    let f64_fallback = |reason: String| -> Result<DispatchRecord, String> {
        if !req.allow_fallback {
            return Err(reason);
        }
        let sv = StateVector::execute(circuit).map_err(|e| e.to_string())?;
        Ok(DispatchRecord {
            requested: Representation::ExactStatevector,
            selected: Representation::ExactStatevector,
            actual: ActualRepresentation::ExactStatevectorF64,
            precision: "complex64".into(),
            bytes: est.bytes,
            fallback_reason: reason,
            p_zero: sv.amps[0].norm_sqr(),
        })
    };

    let Some(sim) = MetalSimulator::new() else {
        return f64_fallback("no Metal GPU device available → f64 CPU fallback".into());
    };
    let gpu = sim.execute(circuit)?;
    let report = report_against_reference(circuit, &gpu);
    match admit_precision(report, &req.precision) {
        PrecisionDecision::AdmitComplex32(_) => Ok(DispatchRecord {
            requested: Representation::ExactStatevector,
            selected: Representation::ExactStatevector,
            actual: ActualRepresentation::MetalGpuComplex32,
            precision: format!("complex32 (metal gpu: {})", sim.device_name()),
            bytes: est.bytes / 2,
            fallback_reason: String::new(),
            p_zero: gpu[0].norm_sqr() as f64,
        }),
        PrecisionDecision::FallbackComplex64 { reason, .. } => f64_fallback(reason),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use atlas_quantum::{Circuit, Gate};

    fn bell() -> Circuit {
        let mut c = Circuit::new(2);
        c.push(Gate::H { q: 0 }).unwrap();
        c.push(Gate::Cx {
            control: 0,
            target: 1,
        })
        .unwrap();
        c
    }

    fn req(rep: Representation, budget: u64, allow_fallback: bool) -> DispatchRequest {
        DispatchRequest {
            representation: rep,
            memory_budget: budget,
            precision: PrecisionContract {
                min_fidelity: 1.0 - 1e-5,
                max_prob_error: 1e-3,
            },
            allow_fallback,
        }
    }

    #[test]
    fn density_matrix_request_actually_runs_density_matrix() {
        let r = execute_with_representation(
            &bell(),
            &req(Representation::DensityMatrix, u64::MAX, false),
        )
        .unwrap();
        assert_eq!(r.actual, ActualRepresentation::DensityMatrix);
        assert_eq!(r.selected, Representation::DensityMatrix);
        assert!(
            (r.p_zero - 0.5).abs() < 1e-9,
            "Bell |00> population 0.5, got {}",
            r.p_zero
        );
    }

    #[test]
    fn exact_request_actually_runs_statevector() {
        let r = execute_with_representation(
            &bell(),
            &req(Representation::ExactStatevector, u64::MAX, false),
        )
        .unwrap();
        assert_eq!(r.actual, ActualRepresentation::ExactStatevectorF64);
        assert!((r.p_zero - 0.5).abs() < 1e-9);
    }

    #[test]
    fn over_budget_exact_without_fallback_is_rejected() {
        // 30-qubit statevector over a tiny budget, no fallback → error.
        let mut c = Circuit::new(30);
        c.push(Gate::H { q: 0 }).unwrap();
        let r =
            execute_with_representation(&c, &req(Representation::ExactStatevector, 1024, false));
        assert!(
            r.is_err(),
            "over-budget exact must be rejected (accuracy not reduced)"
        );
    }

    #[test]
    fn complex32_contract_admits_or_falls_back() {
        let loose = execute_complex32_with_contract(
            &bell(),
            &req(Representation::ExactStatevector, u64::MAX, true),
        )
        .unwrap();
        assert_eq!(loose.actual, ActualRepresentation::Complex32);

        let mut strict = req(Representation::ExactStatevector, u64::MAX, true);
        strict.precision = PrecisionContract {
            min_fidelity: 1.0,
            max_prob_error: 0.0,
        };
        let fb = execute_complex32_with_contract(&bell(), &strict).unwrap();
        assert_eq!(fb.actual, ActualRepresentation::ExactStatevectorF64);
        assert!(!fb.fallback_reason.is_empty());
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn metal_gpu_dispatch_admits_or_falls_back() {
        // Loose contract → GPU single precision is admitted and actually runs on
        // the GPU (device present on this host).
        let loose = execute_metal_gpu_with_contract(
            &bell(),
            &req(Representation::ExactStatevector, u64::MAX, true),
        )
        .unwrap();
        assert_eq!(loose.actual, ActualRepresentation::MetalGpuComplex32);
        assert!(loose.precision.contains("metal gpu"));
        assert!(
            (loose.p_zero - 0.5).abs() < 1e-3,
            "Bell |00> ~0.5, got {}",
            loose.p_zero
        );

        // Impossible (bit-exact) contract → explicit f64 fallback, recorded.
        let mut strict = req(Representation::ExactStatevector, u64::MAX, true);
        strict.precision = PrecisionContract {
            min_fidelity: 1.0,
            max_prob_error: 0.0,
        };
        let fb = execute_metal_gpu_with_contract(&bell(), &strict).unwrap();
        assert_eq!(fb.actual, ActualRepresentation::ExactStatevectorF64);
        assert!(!fb.fallback_reason.is_empty());
    }

    #[test]
    fn mps_request_actually_runs_mps() {
        // M9.1: MPS is now operational and actually executes (no scaffolded
        // fallback). For a Bell state it is exact (no truncation).
        let r = execute_with_representation(
            &bell(),
            &req(Representation::MatrixProductState, u64::MAX, false),
        )
        .unwrap();
        assert_eq!(r.actual, ActualRepresentation::MatrixProductState);
        assert_eq!(r.selected, Representation::MatrixProductState);
        assert!(
            (r.p_zero - 0.5).abs() < 1e-9,
            "Bell |00> population 0.5, got {}",
            r.p_zero
        );
        assert!(
            r.fallback_reason.is_empty(),
            "Bell MPS is exact; no truncation expected, got: {}",
            r.fallback_reason
        );
    }
}
