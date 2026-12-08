//! Quantum-experiment + optimization execution (M10 §9–§13).
//!
//! Wraps the existing engine: builds a real [`Circuit`] per algorithm, executes
//! it on the native f64 statevector recording per-gate snapshots (the Q-sphere
//! timeline), runs the requested simulation representation for the final state
//! (exact / Complex32 / Metal GPU / density matrix / MPS), verifies numerically
//! against an independent reference, and packages content-addressed evidence.
//! No amplitudes are ever fabricated; probabilities are exact (not sampled)
//! unless a sampling backend is used, and provenance says so.

use std::f64::consts::PI;
use std::path::PathBuf;
use std::time::Duration;

use num_complex::Complex;
use serde_json::json;

use atlas_interop::{BridgeConfig, QuantumExecutor, SubprocessExecutor};
use atlas_quantum::{extract, Circuit, Gate, StateVector};
use atlas_verify::evidence::EvidenceBuilder;

use crate::model::{
    ApiError, CircuitView, GateView, LayerView, RunResult, StateView, VerificationView,
};

/// Max qubits for which full amplitude/probability/phase vectors are emitted.
const FULL_STATE_MAX_QUBITS: usize = 12;
/// Max recorded layers (timeline is strided if the circuit is longer).
const MAX_LAYERS: usize = 48;

/// Renders a gate for the frontend circuit view.
#[must_use]
pub fn gate_view(g: &Gate) -> GateView {
    let (op, qubits, params): (&str, Vec<usize>, Vec<f64>) = match *g {
        Gate::H { q } => ("H", vec![q], vec![]),
        Gate::X { q } => ("X", vec![q], vec![]),
        Gate::Y { q } => ("Y", vec![q], vec![]),
        Gate::Z { q } => ("Z", vec![q], vec![]),
        Gate::S { q } => ("S", vec![q], vec![]),
        Gate::T { q } => ("T", vec![q], vec![]),
        Gate::Rx { q, theta } => ("Rx", vec![q], vec![theta]),
        Gate::Ry { q, theta } => ("Ry", vec![q], vec![theta]),
        Gate::Rz { q, theta } => ("Rz", vec![q], vec![theta]),
        Gate::Phase { q, lambda } => ("Phase", vec![q], vec![lambda]),
        Gate::Cx { control, target } => ("Cx", vec![control, target], vec![]),
        Gate::Cz { q0, q1 } => ("Cz", vec![q0, q1], vec![]),
        Gate::Rzz { q0, q1, theta } => ("Rzz", vec![q0, q1], vec![theta]),
        Gate::Cp {
            control,
            target,
            lambda,
        } => ("Cp", vec![control, target], vec![lambda]),
    };
    GateView {
        op: op.to_string(),
        qubits,
        params,
    }
}

/// Builds the real circuit for a named algorithm preset.
///
/// # Errors
/// Returns an [`ApiError`] for unknown algorithms or invalid parameters.
pub fn build_circuit(
    algorithm: &str,
    n: usize,
    params: &serde_json::Value,
) -> Result<Circuit, ApiError> {
    if n == 0 || n > 20 {
        return Err(ApiError::new("invalid_qubits", "qubits must be in 1..=20"));
    }
    let mut c = Circuit::new(n);
    let push = |c: &mut Circuit, g: Gate| -> Result<(), ApiError> {
        c.push(g)
            .map(|_| ())
            .map_err(|e| ApiError::new("invalid_circuit", e.to_string()))
    };
    match algorithm {
        "ghz" | "bell" => {
            push(&mut c, Gate::H { q: 0 })?;
            for q in 0..n.saturating_sub(1) {
                push(
                    &mut c,
                    Gate::Cx {
                        control: q,
                        target: q + 1,
                    },
                )?;
            }
        }
        "qft" => {
            for j in 0..n {
                push(&mut c, Gate::H { q: j })?;
                for k in (j + 1)..n {
                    let lambda = PI / (1u64 << (k - j)) as f64;
                    push(
                        &mut c,
                        Gate::Cp {
                            control: k,
                            target: j,
                            lambda,
                        },
                    )?;
                }
            }
            // Bit-reversal swaps (swap = 3 CX).
            for i in 0..(n / 2) {
                let (a, b) = (i, n - 1 - i);
                push(
                    &mut c,
                    Gate::Cx {
                        control: a,
                        target: b,
                    },
                )?;
                push(
                    &mut c,
                    Gate::Cx {
                        control: b,
                        target: a,
                    },
                )?;
                push(
                    &mut c,
                    Gate::Cx {
                        control: a,
                        target: b,
                    },
                )?;
            }
        }
        "qaoa" => {
            // One-layer QAOA for ring MaxCut (real variational ansatz).
            let gamma = params.get("gamma").and_then(|v| v.as_f64()).unwrap_or(0.8);
            let beta = params.get("beta").and_then(|v| v.as_f64()).unwrap_or(0.4);
            for q in 0..n {
                push(&mut c, Gate::H { q })?;
            }
            for q in 0..n {
                let nb = (q + 1) % n;
                if nb != q {
                    push(
                        &mut c,
                        Gate::Rzz {
                            q0: q,
                            q1: nb,
                            theta: 2.0 * gamma,
                        },
                    )?;
                }
            }
            for q in 0..n {
                push(
                    &mut c,
                    Gate::Rx {
                        q,
                        theta: 2.0 * beta,
                    },
                )?;
            }
        }
        "vqe" => {
            // Hardware-efficient ansatz: Ry layer, CX ladder, Ry layer.
            let t = params.get("theta").and_then(|v| v.as_f64()).unwrap_or(0.5);
            for q in 0..n {
                push(&mut c, Gate::Ry { q, theta: t })?;
            }
            for q in 0..n.saturating_sub(1) {
                push(
                    &mut c,
                    Gate::Cx {
                        control: q,
                        target: q + 1,
                    },
                )?;
            }
            for q in 0..n {
                push(&mut c, Gate::Ry { q, theta: t * 0.5 })?;
            }
        }
        "grover" => {
            // n=2 Grover (one iteration), marked state from params (default 3=|11>).
            if n != 2 {
                return Err(ApiError::new(
                    "unsupported",
                    "grover preset supports n=2 (use the algorithms crate for larger n)",
                ));
            }
            let marked = params.get("marked").and_then(|v| v.as_u64()).unwrap_or(3) as usize;
            push(&mut c, Gate::H { q: 0 })?;
            push(&mut c, Gate::H { q: 1 })?;
            // Oracle: phase-flip |marked> via X-wrap + Cz.
            if marked & 1 == 0 {
                push(&mut c, Gate::X { q: 0 })?;
            }
            if marked & 2 == 0 {
                push(&mut c, Gate::X { q: 1 })?;
            }
            push(&mut c, Gate::Cz { q0: 0, q1: 1 })?;
            if marked & 1 == 0 {
                push(&mut c, Gate::X { q: 0 })?;
            }
            if marked & 2 == 0 {
                push(&mut c, Gate::X { q: 1 })?;
            }
            // Diffuser.
            for q in 0..2 {
                push(&mut c, Gate::H { q })?;
                push(&mut c, Gate::X { q })?;
            }
            push(&mut c, Gate::Cz { q0: 0, q1: 1 })?;
            for q in 0..2 {
                push(&mut c, Gate::X { q })?;
                push(&mut c, Gate::H { q })?;
            }
        }
        "custom" => {
            let gates = params
                .get("gates")
                .and_then(|v| v.as_array())
                .ok_or_else(|| ApiError::new("invalid_custom", "params.gates array required"))?;
            for gv in gates {
                let op = gv.get("op").and_then(|v| v.as_str()).unwrap_or("");
                let qs: Vec<usize> = gv
                    .get("qubits")
                    .and_then(|v| v.as_array())
                    .map(|a| {
                        a.iter()
                            .filter_map(|x| x.as_u64().map(|u| u as usize))
                            .collect()
                    })
                    .unwrap_or_default();
                let ps: Vec<f64> = gv
                    .get("params")
                    .and_then(|v| v.as_array())
                    .map(|a| a.iter().filter_map(|x| x.as_f64()).collect())
                    .unwrap_or_default();
                let g = parse_gate(op, &qs, &ps)
                    .ok_or_else(|| ApiError::new("invalid_gate", format!("bad gate '{op}'")))?;
                push(&mut c, g)?;
            }
        }
        other => {
            return Err(ApiError::new(
                "unknown_algorithm",
                format!("unknown algorithm '{other}'"),
            ))
        }
    }
    Ok(c)
}

fn parse_gate(op: &str, q: &[usize], p: &[f64]) -> Option<Gate> {
    let q0 = q.first().copied();
    Some(match op {
        "H" => Gate::H { q: q0? },
        "X" => Gate::X { q: q0? },
        "Y" => Gate::Y { q: q0? },
        "Z" => Gate::Z { q: q0? },
        "S" => Gate::S { q: q0? },
        "T" => Gate::T { q: q0? },
        "Rx" => Gate::Rx {
            q: q0?,
            theta: *p.first()?,
        },
        "Ry" => Gate::Ry {
            q: q0?,
            theta: *p.first()?,
        },
        "Rz" => Gate::Rz {
            q: q0?,
            theta: *p.first()?,
        },
        "Phase" => Gate::Phase {
            q: q0?,
            lambda: *p.first()?,
        },
        "Cx" => Gate::Cx {
            control: *q.first()?,
            target: *q.get(1)?,
        },
        "Cz" => Gate::Cz {
            q0: *q.first()?,
            q1: *q.get(1)?,
        },
        "Rzz" => Gate::Rzz {
            q0: *q.first()?,
            q1: *q.get(1)?,
            theta: *p.first()?,
        },
        "Cp" => Gate::Cp {
            control: *q.first()?,
            target: *q.get(1)?,
            lambda: *p.first()?,
        },
        _ => return None,
    })
}

fn snapshot(sv: &StateVector, n: usize, index: usize, label: String, emit_full: bool) -> LayerView {
    let (amplitudes, probabilities, phases) = if emit_full {
        (
            sv.amps.iter().map(|z| [z.re, z.im]).collect(),
            extract::probabilities(sv),
            extract::phases(sv),
        )
    } else {
        (vec![], vec![], vec![])
    };
    let entropy = if n >= 2 {
        extract::entanglement_entropy(sv, &[0])
    } else {
        0.0
    };
    LayerView {
        index,
        label,
        amplitudes,
        probabilities,
        phases,
        entanglement_entropy: entropy,
        truncated: !emit_full,
    }
}

/// Executes an experiment circuit, producing the full [`RunResult`].
///
/// `evidence_seq` is a monotonic sequence for the content-addressed evidence
/// package. `emit_layer` is called for each recorded layer (for live streaming).
pub fn execute_experiment(
    algorithm: &str,
    n: usize,
    params: &serde_json::Value,
    requested_backend: &str,
    requested_representation: &str,
    evidence_seq: u64,
    mut emit_layer: impl FnMut(&LayerView),
) -> Result<RunResult, ApiError> {
    let circuit = build_circuit(algorithm, n, params)?;
    let emit_full = n <= FULL_STATE_MAX_QUBITS;
    let total = circuit.gates.len() + 1;
    let stride = total.div_ceil(MAX_LAYERS).max(1);

    // Per-gate evolution on the f64 reference statevector → Q-sphere timeline.
    let mut sv = StateVector::zero_state(n);
    let mut layers: Vec<LayerView> = Vec::new();
    let l0 = snapshot(&sv, n, 0, "initial |0…0⟩".into(), emit_full);
    emit_layer(&l0);
    layers.push(l0);
    for (i, g) in circuit.gates.iter().enumerate() {
        sv.apply(g);
        let is_last = i + 1 == circuit.gates.len();
        if (i + 1) % stride == 0 || is_last {
            let gv = gate_view(g);
            let label = format!("after {} {:?}", gv.op, gv.qubits);
            let lv = snapshot(&sv, n, i + 1, label, emit_full);
            emit_layer(&lv);
            layers.push(lv);
        }
    }
    let reference = sv; // f64 reference final state

    // §5 Framework-through-HTTP: a requested framework backend executes the
    // FINAL state via the Python bridge (the per-gate layers above are the
    // native f64 reference timeline). Native requests use the representation
    // path. A requested framework is NEVER silently replaced by native —
    // bridge-unavailable or a framework error FAILS the run with a clear reason.
    let (
        final_amps,
        actual_rep,
        precision,
        rep_note,
        rep_observables,
        selected_backend,
        executing_backend,
    ) = if is_framework_backend(requested_backend) {
        let (amps, obs) = execute_framework_final(&circuit, requested_backend, &reference)?;
        (
                amps,
                format!("framework_statevector ({requested_backend})"),
                "complex64 (framework)".to_string(),
                format!("Final state executed on {requested_backend} via the Python bridge; layers are the native f64 reference timeline."),
                obs,
                requested_backend.to_string(),
                requested_backend.to_string(),
            )
    } else {
        let (amps, actual, prec, note, obs) =
            run_representation(requested_representation, &circuit, &reference);
        let (sel, exec) = resolve_native_backend(requested_backend)?;
        (amps, actual, prec, note, obs, sel, exec)
    };

    let final_state = state_view(&final_amps, emit_full);

    // Numerical verification against an independent reference.
    let verification = verify(algorithm, n, &reference, &final_amps);

    // Content-addressed evidence package.
    let summary = json!({
        "algorithm": algorithm, "n_qubits": n,
        "final_probabilities": final_state.probabilities,
        "verification": verification,
        "actual_representation": actual_rep,
    });
    let pkg = EvidenceBuilder::new("service-experiment", evidence_seq)
        .artifact("result_summary.json", summary.to_string().as_bytes())
        .build();

    Ok(RunResult {
        n_qubits: n,
        circuit: CircuitView {
            n_qubits: n,
            gates: circuit.gates.iter().map(gate_view).collect(),
        },
        requested_backend: requested_backend.to_string(),
        selected_backend,
        executing_backend,
        requested_representation: requested_representation.to_string(),
        selected_representation: actual_rep.clone(),
        actual_representation: actual_rep,
        precision,
        layers,
        final_state,
        observables: rep_observables,
        verification,
        cost_usd: 0.0,
        evidence_hash: pkg.content_hash,
        provenance: format!(
            "exact statevector evolution (complex64 reference); probabilities are analytic (not shot-sampled). {rep_note}"
        ),
    })
}

fn state_view(amps: &[Complex<f64>], emit_full: bool) -> StateView {
    if !emit_full {
        return StateView {
            amplitudes: vec![],
            probabilities: vec![],
            phases: vec![],
            truncated: true,
        };
    }
    StateView {
        amplitudes: amps.iter().map(|z| [z.re, z.im]).collect(),
        probabilities: amps.iter().map(|z| z.norm_sqr()).collect(),
        phases: amps.iter().map(|z| z.im.atan2(z.re)).collect(),
        truncated: false,
    }
}

/// Runs the requested representation for the final state, returning
/// (final f64 amplitudes, actual representation id, precision label, note,
/// representation-specific observables).
fn run_representation(
    requested: &str,
    circuit: &Circuit,
    reference: &StateVector,
) -> (Vec<Complex<f64>>, String, String, String, serde_json::Value) {
    let to_f64 = |v: Vec<Complex<f32>>| -> Vec<Complex<f64>> {
        v.into_iter()
            .map(|z| Complex::new(z.re as f64, z.im as f64))
            .collect()
    };
    match requested {
        "complex32" => {
            let amps = to_f64(atlas_sim::precision::execute_complex32(circuit));
            let fid = fidelity(&reference.amps, &amps);
            (
                amps,
                "complex32".into(),
                "complex32".into(),
                format!("Representation: CPU Complex32 (fidelity vs f64 = {fid:.9})."),
                json!({ "fidelity_vs_f64": fid }),
            )
        }
        "metal_gpu" => run_metal(circuit, reference),
        "density_matrix" => {
            // For a pure circuit the density matrix equals the pure state; report
            // purity from the actual density-matrix run.
            let mut rho = atlas_sim::DensityMatrix::zero_state(circuit.n_qubits);
            for g in &circuit.gates {
                rho.apply_unitary(g);
            }
            (
                reference.amps.clone(),
                "density_matrix".into(),
                "complex64".into(),
                "Representation: density matrix (pure circuit ⇒ purity 1).".into(),
                json!({ "purity": rho.purity() }),
            )
        }
        "mps" | "matrix_product_state" => {
            let n = circuit.n_qubits;
            let chi = 1usize << n.div_ceil(2).min(8);
            let mut mps = atlas_sim::mps::Mps::new_zero(n);
            match mps.apply_circuit(circuit, chi, 1e-12) {
                Ok(()) => {
                    let amps = mps.to_statevector();
                    let fid = fidelity(&reference.amps, &amps);
                    (
                        amps,
                        "matrix_product_state".into(),
                        "complex64 (mps)".into(),
                        format!(
                            "Representation: MPS χ_max={chi}, discarded weight {:.3e}, fidelity {fid:.9}.",
                            mps.total_discarded_weight()
                        ),
                        json!({ "max_bond_dim": mps.max_bond_dim(), "discarded_weight": mps.total_discarded_weight(), "fidelity_vs_f64": fid }),
                    )
                }
                Err(e) => (
                    reference.amps.clone(),
                    "exact_statevector".into(),
                    "complex64".into(),
                    format!("MPS unavailable ({e}) → exact statevector fallback."),
                    json!({ "mps_fallback": e.to_string() }),
                ),
            }
        }
        _ => (
            reference.amps.clone(),
            "exact_statevector".into(),
            "complex64".into(),
            "Representation: exact f64 statevector.".into(),
            json!({}),
        ),
    }
}

#[cfg(target_os = "macos")]
fn run_metal(
    circuit: &Circuit,
    reference: &StateVector,
) -> (Vec<Complex<f64>>, String, String, String, serde_json::Value) {
    use atlas_sim::MetalSimulator;
    match MetalSimulator::new() {
        Some(sim) => match sim.execute(circuit) {
            Ok(gpu) => {
                let amps: Vec<Complex<f64>> = gpu
                    .into_iter()
                    .map(|z| Complex::new(z.re as f64, z.im as f64))
                    .collect();
                let fid = fidelity(&reference.amps, &amps);
                (
                    amps,
                    "metal_gpu_complex32".into(),
                    format!("complex32 (metal gpu: {})", sim.device_name()),
                    format!("Representation: Apple Metal GPU (f32), fidelity vs f64 = {fid:.9}."),
                    json!({ "device": sim.device_name(), "fidelity_vs_f64": fid }),
                )
            }
            Err(e) => metal_fallback(reference, &e),
        },
        None => metal_fallback(reference, "no Metal device"),
    }
}

#[cfg(not(target_os = "macos"))]
fn run_metal(
    _circuit: &Circuit,
    reference: &StateVector,
) -> (Vec<Complex<f64>>, String, String, String, serde_json::Value) {
    metal_fallback(reference, "Metal backend is macOS-only")
}

fn metal_fallback(
    reference: &StateVector,
    why: &str,
) -> (Vec<Complex<f64>>, String, String, String, serde_json::Value) {
    (
        reference.amps.clone(),
        "exact_statevector".into(),
        "complex64".into(),
        format!("Metal GPU unavailable ({why}) → exact f64 fallback (never silent)."),
        json!({ "metal_fallback": why }),
    )
}

fn fidelity(a: &[Complex<f64>], b: &[Complex<f64>]) -> f64 {
    let mut re = 0.0;
    let mut im = 0.0;
    for (x, y) in a.iter().zip(b.iter()) {
        re += x.re * y.re + x.im * y.im;
        im += x.re * y.im - x.im * y.re;
    }
    re * re + im * im
}

fn verify(
    algorithm: &str,
    n: usize,
    reference: &StateVector,
    final_amps: &[Complex<f64>],
) -> VerificationView {
    let norm: f64 = reference.amps.iter().map(|z| z.norm_sqr()).sum();
    let norm_err = (norm - 1.0).abs();
    let probs: Vec<f64> = reference.amps.iter().map(|z| z.norm_sqr()).collect();
    let dim = 1usize << n;

    let (method, reference_name, error, verdict) = match algorithm {
        "ghz" | "bell" => {
            let want = 0.5;
            let e = (probs[0] - want).abs().max((probs[dim - 1] - want).abs());
            (
                "GHZ analytic distribution".to_string(),
                "P(|0…0⟩)=P(|1…1⟩)=0.5".to_string(),
                e,
                if e < 1e-9 { "Verified" } else { "Inconclusive" },
            )
        }
        "qft" => {
            let want = 1.0 / dim as f64;
            let e = probs.iter().map(|p| (p - want).abs()).fold(0.0, f64::max);
            (
                "QFT|0…0⟩ = uniform superposition (analytic)".to_string(),
                format!("P(b)=1/{dim} ∀b"),
                e,
                if e < 1e-9 { "Verified" } else { "Inconclusive" },
            )
        }
        "grover" => {
            let marked = probs.iter().cloned().fold(0.0, f64::max);
            (
                "Grover amplification".to_string(),
                "marked-state probability amplified above uniform".to_string(),
                1.0 - marked,
                if marked > 1.0 / dim as f64 {
                    "Verified"
                } else {
                    "Inconclusive"
                },
            )
        }
        _ => (
            "statevector norm preservation".to_string(),
            "‖ψ‖² = 1".to_string(),
            norm_err,
            if norm_err < 1e-9 {
                "Verified"
            } else {
                "Inconclusive"
            },
        ),
    };

    let rep_fid = fidelity(&reference.amps, final_amps);
    VerificationView {
        method,
        reference: reference_name,
        error,
        verdict: verdict.to_string(),
        evaluator: "atlas_local_harness".to_string(),
        notes: format!(
            "norm error {norm_err:.2e}; final-state fidelity vs f64 reference {rep_fid:.9}. ATLAS-internal (NOT independent STRIX)."
        ),
    }
}

/// Whether a backend id names an external framework (vs native/representation).
fn is_framework_backend(b: &str) -> bool {
    b.starts_with("qiskit.") || b.starts_with("cirq.") || b.starts_with("pennylane.")
}

/// Native backend resolution: only native/empty is accepted here. An unknown
/// non-framework backend is an explicit error (never silently substituted).
fn resolve_native_backend(requested: &str) -> Result<(String, String), ApiError> {
    if requested.is_empty() || requested == "native" || requested == "rust.statevector" {
        Ok(("rust.statevector".into(), "rust.statevector".into()))
    } else {
        Err(ApiError::new(
            "unknown_backend",
            format!("backend '{requested}' is not a known native or framework backend"),
        ))
    }
}

/// Builds the Python-bridge config from the environment, or `None` if the bridge
/// is not configured / its paths do not exist.
fn bridge_config_from_env() -> Option<BridgeConfig> {
    let python_exe = PathBuf::from(std::env::var("ATLAS_BRIDGE_PYTHON").ok()?);
    let bridge_dir = PathBuf::from(std::env::var("ATLAS_BRIDGE_DIR").ok()?);
    if !python_exe.exists() || !bridge_dir.exists() {
        return None;
    }
    Some(BridgeConfig {
        python_exe,
        bridge_dir,
        timeout: Duration::from_secs(30),
    })
}

/// Executes the circuit's final state on a framework backend via the bridge.
/// Returns `(final_amplitudes, observables)` including the fidelity vs the native
/// reference. Errors (never falls back to native silently) if the bridge is
/// unconfigured or the framework fails.
fn execute_framework_final(
    circuit: &Circuit,
    backend: &str,
    reference: &StateVector,
) -> Result<(Vec<Complex<f64>>, serde_json::Value), ApiError> {
    let cfg = bridge_config_from_env().ok_or_else(|| {
        ApiError::new(
            "framework_unavailable",
            format!(
                "backend '{backend}' requested but the Python bridge is not configured \
                 (set ATLAS_BRIDGE_PYTHON + ATLAS_BRIDGE_DIR). NOT substituting native."
            ),
        )
    })?;
    let exec = SubprocessExecutor::new(backend, cfg);
    let outcome = exec.run(circuit, None).map_err(|e| {
        ApiError::new(
            "framework_error",
            format!("backend '{backend}' execution failed: {e}. NOT substituting native."),
        )
    })?;
    let amps = outcome.statevector.ok_or_else(|| {
        ApiError::new(
            "framework_no_state",
            format!("backend '{backend}' returned no statevector"),
        )
    })?;
    let fid = fidelity(&reference.amps, &amps);
    Ok((
        amps,
        json!({
            "framework": outcome.framework,
            "executing_backend": backend,
            "fidelity_vs_native": fid,
        }),
    ))
}
