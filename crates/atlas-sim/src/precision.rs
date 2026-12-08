//! M8.1.1 — Complex32 precision contract (GPU-precision readiness).
//!
//! GPUs (incl. Apple Metal) are single-precision-first, so ATLAS defines a
//! distinct **Complex32** precision contract: an `f32` statevector simulator
//! whose results are validated against the **preserved Complex64 CPU reference**
//! (fidelity, probability error, amplitude error, norm drift). Execution is
//! admitted only when the measured f32 error satisfies the requested accuracy;
//! otherwise it is **rejected with an explicit fallback to f64** — never a silent
//! substitution.
//!
//! The actual Metal GPU kernels are **not yet implemented** (see
//! [`MetalStatus`]); this f32 CPU path establishes and verifies the precision
//! contract they must satisfy. No GPU acceleration is claimed.

use num_complex::Complex;
use serde::{Deserialize, Serialize};

use atlas_quantum::{Circuit, Gate, StateVector};

type C32 = Complex<f32>;

/// Executes a circuit in single precision (`Complex32`) on the CPU, mirroring
/// the f64 kernels. Returns the f32 amplitudes.
#[must_use]
pub fn execute_complex32(circuit: &Circuit) -> Vec<C32> {
    let dim = 1usize << circuit.n_qubits;
    let mut amps = vec![C32::new(0.0, 0.0); dim];
    amps[0] = C32::new(1.0, 0.0);
    for g in &circuit.gates {
        apply_c32(&mut amps, g);
    }
    amps
}

fn to_c32(z: atlas_core::Complex64) -> C32 {
    C32::new(z.re as f32, z.im as f32)
}

fn apply_c32(amps: &mut [C32], gate: &Gate) {
    if let Some((q, m)) = gate.single_qubit_matrix() {
        let step = 1usize << q;
        let (u00, u01, u10, u11) = (to_c32(m[0]), to_c32(m[1]), to_c32(m[2]), to_c32(m[3]));
        let mut i = 0;
        while i < amps.len() {
            if i & step == 0 {
                let a = amps[i];
                let b = amps[i | step];
                amps[i] = u00 * a + u01 * b;
                amps[i | step] = u10 * a + u11 * b;
            }
            i += 1;
        }
        return;
    }
    match *gate {
        Gate::Cx { control, target } => {
            let (cs, ts) = (1usize << control, 1usize << target);
            for i in 0..amps.len() {
                if (i & cs != 0) && (i & ts == 0) {
                    amps.swap(i, i | ts);
                }
            }
        }
        Gate::Cz { q0, q1 } => {
            let (s0, s1) = (1usize << q0, 1usize << q1);
            for (i, a) in amps.iter_mut().enumerate() {
                if (i & s0 != 0) && (i & s1 != 0) {
                    *a = -*a;
                }
            }
        }
        Gate::Cp {
            control,
            target,
            lambda,
        } => {
            let (sc, st) = (1usize << control, 1usize << target);
            let phase = C32::new((lambda as f32).cos(), (lambda as f32).sin());
            for (i, a) in amps.iter_mut().enumerate() {
                if (i & sc != 0) && (i & st != 0) {
                    *a *= phase;
                }
            }
        }
        Gate::Rzz { q0, q1, theta } => {
            let (s0, s1) = (1usize << q0, 1usize << q1);
            let half = theta as f32 / 2.0;
            let same = C32::new(half.cos(), -half.sin());
            let diff = C32::new(half.cos(), half.sin());
            for (i, a) in amps.iter_mut().enumerate() {
                let b0 = i & s0 != 0;
                let b1 = i & s1 != 0;
                *a *= if b0 == b1 { same } else { diff };
            }
        }
        _ => unreachable!("single-qubit handled above"),
    }
}

/// Numerical report comparing a Complex32 result to the Complex64 reference.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Complex32Report {
    /// State fidelity `|⟨f64|f32⟩|²`.
    pub fidelity: f64,
    /// Max per-basis probability error.
    pub max_prob_error: f64,
    /// Max per-amplitude error (magnitude).
    pub max_amp_error: f64,
    /// Norm of the f32 state (should be ≈1).
    pub f32_norm: f64,
    /// Norm drift `|‖f32‖ − 1|`.
    pub norm_drift: f64,
}

/// Validates the Complex32 execution of `circuit` against the Complex64 CPU
/// reference.
#[must_use]
pub fn validate_complex32(circuit: &Circuit) -> Complex32Report {
    let reference = StateVector::execute(circuit).expect("f64 reference");
    let f32_amps = execute_complex32(circuit);

    let mut overlap_re = 0.0f64;
    let mut overlap_im = 0.0f64;
    let mut max_prob_error = 0.0f64;
    let mut max_amp_error = 0.0f64;
    let mut f32_norm = 0.0f64;
    for (r, a) in reference.amps.iter().zip(f32_amps.iter()) {
        let af = atlas_core::Complex64::new(a.re as f64, a.im as f64);
        overlap_re += r.re * af.re + r.im * af.im;
        overlap_im += r.re * af.im - r.im * af.re;
        max_amp_error = max_amp_error.max((r - af).norm());
        max_prob_error = max_prob_error.max((r.norm_sqr() - af.norm_sqr()).abs());
        f32_norm += af.norm_sqr();
    }
    Complex32Report {
        fidelity: overlap_re * overlap_re + overlap_im * overlap_im,
        max_prob_error,
        max_amp_error,
        f32_norm,
        norm_drift: (f32_norm - 1.0).abs(),
    }
}

/// A requested-accuracy precision contract.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PrecisionContract {
    /// Minimum acceptable fidelity vs the f64 reference.
    pub min_fidelity: f64,
    /// Maximum acceptable probability error.
    pub max_prob_error: f64,
}

/// Decision of the precision gate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum PrecisionDecision {
    /// Complex32 meets the requested accuracy.
    AdmitComplex32(Complex32Report),
    /// Complex32 insufficient → fall back to Complex64 (never silent).
    FallbackComplex64 {
        /// The measured report.
        report: Complex32Report,
        /// Why f32 was rejected.
        reason: String,
    },
}

/// Admits Complex32 only if it satisfies the contract; otherwise mandates f64
/// fallback with an explicit reason.
#[must_use]
pub fn admit_precision(report: Complex32Report, contract: &PrecisionContract) -> PrecisionDecision {
    if report.fidelity >= contract.min_fidelity && report.max_prob_error <= contract.max_prob_error
    {
        PrecisionDecision::AdmitComplex32(report)
    } else {
        PrecisionDecision::FallbackComplex64 {
            report,
            reason: format!(
                "Complex32 fidelity {:.9} / prob_error {:.2e} does not meet contract (min_fidelity {}, max_prob_error {:.2e}) → f64 fallback",
                report.fidelity, report.max_prob_error, contract.min_fidelity, contract.max_prob_error
            ),
        }
    }
}

/// Status of the Apple Metal GPU backend (honest classification).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MetalStatus {
    /// Whether a Metal device was discovered.
    pub device_discovered: bool,
    /// Discovered device name, if any.
    pub device: Option<String>,
    /// Whether the GPU compute kernels are implemented (honest: not yet).
    pub kernels_implemented: bool,
    /// The precision contract GPU execution must satisfy.
    pub precision: String,
    /// Maturity note.
    pub note: String,
}

impl MetalStatus {
    /// The current, honest Metal status: device discoverable, f32 precision
    /// contract defined + verified on CPU, GPU kernels not yet implemented.
    #[must_use]
    pub fn current(device: Option<String>) -> Self {
        Self {
            device_discovered: device.is_some(),
            device,
            kernels_implemented: false,
            precision: "Complex32 (f32) — contract defined & CPU-verified".into(),
            note: "metal crate (0.33) available; GPU statevector kernels are unfinished engineering (MSL shaders + reviewed FFI). No GPU acceleration claimed; f64 CPU remains the reference.".into(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn circuit(n: usize) -> Circuit {
        let mut c = Circuit::new(n);
        for q in 0..n {
            c.push(Gate::H { q }).unwrap();
        }
        for q in 0..n {
            c.push(Gate::Rzz {
                q0: q,
                q1: (q + 1) % n,
                theta: 0.37,
            })
            .unwrap();
            c.push(Gate::Rx { q, theta: 0.9 }).unwrap();
        }
        c
    }

    #[test]
    fn complex32_is_high_fidelity_vs_f64() {
        let r = validate_complex32(&circuit(6));
        // f32 should track f64 very closely for a modest circuit.
        assert!(r.fidelity > 1.0 - 1e-6, "fidelity {}", r.fidelity);
        assert!(r.max_prob_error < 1e-4, "prob error {}", r.max_prob_error);
        assert!(r.norm_drift < 1e-3, "norm drift {}", r.norm_drift);
        // But it is genuinely single precision — not bit-exact with f64.
        assert!(
            r.max_amp_error > 0.0,
            "f32 should differ from f64 at some ULP"
        );
    }

    #[test]
    fn precision_contract_admits_when_accurate() {
        let r = validate_complex32(&circuit(4));
        let contract = PrecisionContract {
            min_fidelity: 1.0 - 1e-5,
            max_prob_error: 1e-3,
        };
        assert!(matches!(
            admit_precision(r, &contract),
            PrecisionDecision::AdmitComplex32(_)
        ));
    }

    #[test]
    fn precision_contract_falls_back_when_too_strict() {
        // Demand exact f64-level fidelity → f32 cannot meet it → explicit fallback.
        let r = validate_complex32(&circuit(5));
        let contract = PrecisionContract {
            min_fidelity: 1.0,
            max_prob_error: 0.0,
        };
        match admit_precision(r, &contract) {
            PrecisionDecision::FallbackComplex64 { reason, .. } => {
                assert!(reason.contains("f64 fallback"));
            }
            _ => panic!("should have fallen back to f64"),
        }
    }

    #[test]
    fn metal_status_is_honest() {
        let s = MetalStatus::current(Some("Apple M5 Max".into()));
        assert!(s.device_discovered);
        assert!(
            !s.kernels_implemented,
            "must not claim GPU kernels implemented"
        );
    }
}
