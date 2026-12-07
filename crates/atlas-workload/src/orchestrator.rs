//! End-to-end orchestration of the memory-allocation workload.
//!
//! This is the mandated acceptance pipeline: a workload enters the Rust runtime,
//! ATLAS builds its mathematical formulation, encodes a QUBO/Ising, selects a
//! backend, constructs and executes a canonical parameterized circuit across the
//! native Rust simulator and (when available) Qiskit/Cirq/PennyLane, computes
//! gradients natively and via PennyLane, verifies cross-framework agreement,
//! publishes genuine quantum-state telemetry, reconstructs and verifies candidate
//! solutions, and compares against an independent classical reference.
//!
//! Every emitted state is identified by provenance: digital-twin (native Rust)
//! states produced during optimization are tagged `rust`, while each framework's
//! execution is recorded with that framework's own provenance.

use atlas_algorithms::{backend::StatevectorBackend, qaoa::QaoaObserver, Qaoa, VariationalMethod};
use atlas_core::{OptimizationProblem, Result, TOL};
use atlas_interop::{
    executor::probe_capabilities, protocol::Provenance as IProv, select, state_fidelity,
    BridgeConfig, ExecutionRequirements, NativeExecutor, QuantumExecutor, Registry,
    SelectionPolicy, SubprocessExecutor,
};
use atlas_observatory::{event::ExecutionProvenance, EventPayload};
use atlas_opt::{encode, qubo_to_ising, BruteForce, ClassicalSolver, EncodeConfig, Ising};
use atlas_quantum::{extract, Circuit, DiagonalHamiltonian, StateVector};
use atlas_twin::{QuantumDigitalTwin, TwinConfig};
use serde::{Deserialize, Serialize};

use crate::memory::MemoryAllocationWorkload;

/// Workload execution configuration.
#[derive(Debug, Clone)]
pub struct WorkloadConfig {
    /// Digital-twin resource budget.
    pub twin: TwinConfig,
    /// QAOA circuit depth.
    pub qaoa_depth: usize,
    /// Optional Python-bridge configuration (None → native-only execution).
    pub bridge: Option<BridgeConfig>,
    /// PennyLane differentiation method (e.g. `"parameter-shift"`).
    pub diff_method: String,
}

impl Default for WorkloadConfig {
    fn default() -> Self {
        Self {
            twin: TwinConfig::default(),
            qaoa_depth: 2,
            bridge: None,
            diff_method: "parameter-shift".into(),
        }
    }
}

/// Record of one backend executing the canonical circuit.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BackendExecutionRecord {
    /// Backend id.
    pub backend_id: String,
    /// Framework.
    pub framework: String,
    /// Whether execution succeeded.
    pub ok: bool,
    /// Hamiltonian expectation (if returned).
    pub expectation: Option<f64>,
    /// State fidelity vs the native Rust statevector (if comparable).
    pub fidelity_vs_native: Option<f64>,
    /// Device / provenance label.
    pub device: String,
    /// Note (e.g. error message or precision caveat).
    pub note: String,
}

/// Record of a gradient computation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GradientRecord {
    /// Backend id.
    pub backend_id: String,
    /// Differentiation method.
    pub diff_method: String,
    /// Objective value.
    pub value: f64,
    /// Gradient vector.
    pub gradient: Vec<f64>,
    /// Max abs difference vs native Rust gradient (if comparable).
    pub max_abs_diff_vs_native: Option<f64>,
}

/// A reconstructed candidate allocation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Candidate {
    /// Basis-state index (over extended QUBO variables).
    pub basis_index: usize,
    /// Selection over the original items.
    pub selection: Vec<bool>,
    /// Names of selected items.
    pub selected_names: Vec<String>,
    /// Memory used.
    pub memory_used: i64,
    /// Total utility.
    pub utility: f64,
    /// Whether the budget constraint is satisfied.
    pub feasible: bool,
    /// QUBO energy of the (extended) assignment.
    pub qubo_energy: f64,
    /// Probability mass on this basis state in the final QAOA state.
    pub probability: f64,
}

/// Independent classical reference solution.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClassicalReference {
    /// Selection over original items.
    pub selection: Vec<bool>,
    /// Selected names.
    pub selected_names: Vec<String>,
    /// QUBO energy.
    pub qubo_energy: f64,
    /// Utility.
    pub utility: f64,
    /// Memory used.
    pub memory_used: i64,
    /// Feasible under the budget.
    pub feasible: bool,
}

/// Cross-framework numerical verification summary.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrossFrameworkVerification {
    /// Per-backend execution records.
    pub executions: Vec<BackendExecutionRecord>,
    /// Gradient records (native + framework).
    pub gradients: Vec<GradientRecord>,
    /// Minimum state fidelity observed across frameworks (vs native).
    pub min_fidelity: f64,
    /// Max expectation deviation across frameworks (vs native).
    pub max_expectation_dev: f64,
    /// Max gradient deviation (PennyLane vs native), if computed.
    pub max_gradient_dev: Option<f64>,
    /// Whether all comparisons passed their tolerances.
    pub all_consistent: bool,
}

/// The full workload report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkloadReport {
    /// Number of original decision variables.
    pub num_items: usize,
    /// Extended QUBO variable count (items + slack).
    pub num_qubo_vars: usize,
    /// Penalty weight used in encoding.
    pub penalty: f64,
    /// Statevector bytes for the extended problem.
    pub statevector_bytes: u64,
    /// Backend chosen for primary execution + rationale.
    pub selected_backend: String,
    /// Selection rationale.
    pub selection_rationale: String,
    /// Operational backends discovered.
    pub available_backends: Vec<String>,
    /// QAOA depth.
    pub qaoa_depth: usize,
    /// Best QAOA angles.
    pub best_params: Vec<f64>,
    /// Best QAOA expectation ⟨H_C⟩.
    pub best_expectation: f64,
    /// QAOA outer iterations performed.
    pub qaoa_iterations: usize,
    /// Native differentiation method label.
    pub native_diff_method: String,
    /// Final native gradient L2 norm.
    pub final_grad_norm: f64,
    /// Cross-framework verification.
    pub verification: CrossFrameworkVerification,
    /// Best reconstructed feasible candidate (ATLAS recommendation).
    pub recommendation: Option<Candidate>,
    /// Raw most-probable candidate (may be infeasible).
    pub argmax_candidate: Candidate,
    /// Top candidates by probability.
    pub top_candidates: Vec<Candidate>,
    /// Classical reference solution.
    pub classical_reference: ClassicalReference,
    /// Whether QAOA's recommendation matches the classical optimum's utility.
    pub matches_classical_utility: bool,
    /// Human-readable notes (honesty log).
    pub notes: Vec<String>,
}

struct EmittingObserver<'a> {
    emit: &'a mut dyn FnMut(EventPayload),
    ising: &'a Ising,
}

impl QaoaObserver for EmittingObserver<'_> {
    fn on_start(&mut self, n_qubits: usize, depth: usize) {
        (self.emit)(EventPayload::SimulationMetadata {
            representation: "statevector".into(),
            precision: "f64".into(),
            n_qubits,
            exact: true,
        });
        (self.emit)(EventPayload::AlgorithmSelected {
            algorithm: "qaoa".into(),
            rationale: format!("variational QAOA depth {depth}"),
            n_qubits,
        });
    }

    fn on_circuit(&mut self, circuit: &Circuit) {
        (self.emit)(EventPayload::CircuitDefined {
            circuit: circuit.clone(),
        });
    }

    fn on_parameters(&mut self, iteration: usize, params: &[f64]) {
        (self.emit)(EventPayload::ParameterUpdate {
            iteration,
            params: params.to_vec(),
        });
    }

    fn on_convergence(&mut self, iteration: usize, best_value: f64) {
        (self.emit)(EventPayload::OptimizationConvergence {
            iteration,
            best_value,
        });
    }

    fn on_intermediate_state(&mut self, _layer: usize, state: &StateVector) {
        // Genuine digital-twin (native Rust) state evolution.
        let probs: Vec<f64> = state.amps.iter().map(|a| a.norm_sqr()).collect();
        (self.emit)(EventPayload::BasisProbabilities {
            probabilities: probs,
        });
        let real: Vec<f64> = state.amps.iter().map(|a| a.re).collect();
        let imag: Vec<f64> = state.amps.iter().map(|a| a.im).collect();
        let rel = extract::relative_phases(state, 0, 1e-9);
        (self.emit)(EventPayload::Amplitudes {
            real,
            imag,
            relative_phases: rel,
        });
        let entropy = extract::entanglement_entropy(state, &[0]);
        (self.emit)(EventPayload::EntanglementMetrics {
            partition: vec![0],
            entropy_bits: entropy,
        });
        let ham = DiagonalHamiltonian::from_ising(self.ising.clone());
        (self.emit)(EventPayload::HamiltonianExpectation {
            value: ham.expectation(state),
        });
    }
}

fn emit_provenance(emit: &mut dyn FnMut(EventPayload), p: &IProv, backend: &str) {
    emit(EventPayload::Provenance(ExecutionProvenance {
        simulated: p.simulated,
        physical: p.physical,
        backend: backend.to_string(),
    }));
}

fn make_candidate(
    workload: &MemoryAllocationWorkload,
    problem: &OptimizationProblem,
    encoding_project: &dyn Fn(&[bool]) -> Vec<bool>,
    qubo: &atlas_opt::Qubo,
    basis_index: usize,
    n: usize,
    probability: f64,
) -> Candidate {
    let ext_bits: Vec<bool> = (0..n).map(|q| (basis_index >> q) & 1 == 1).collect();
    let selection = encoding_project(&ext_bits);
    let selected_names: Vec<String> = workload
        .items
        .iter()
        .zip(selection.iter())
        .filter(|(_, &s)| s)
        .map(|(it, _)| it.name.clone())
        .collect();
    let feasible = problem.feasibility(&selection, TOL).feasible;
    Candidate {
        basis_index,
        selected_names,
        memory_used: workload.memory_used(&selection),
        utility: workload.total_utility(&selection),
        feasible,
        qubo_energy: qubo.energy(&ext_bits),
        probability,
        selection,
    }
}

/// Runs the full workload, emitting telemetry via `emit`.
///
/// # Errors
/// Propagates problem construction, encoding, twin, and QAOA errors.
pub fn run_workload(
    workload: &MemoryAllocationWorkload,
    config: &WorkloadConfig,
    emit: &mut dyn FnMut(EventPayload),
) -> Result<WorkloadReport> {
    let mut notes: Vec<String> = Vec::new();

    // 1-2. Formulation → QUBO → Ising.
    let problem = workload.to_problem()?;
    let encoding = encode(&problem, &EncodeConfig::default())?;
    let qubo = encoding.qubo.clone();
    let ising = qubo_to_ising(&qubo);
    let n = ising.n;

    // 3. Digital-twin admission (resource budget).
    let twin = QuantumDigitalTwin::new(config.twin);
    let probe = Circuit::new(n);
    let estimate = match twin.admit(&probe) {
        Ok(e) => e,
        Err(err) => {
            emit(EventPayload::ResourceLimit {
                resource: "statevector".into(),
                required_bytes: QuantumDigitalTwin::statevector_bytes(n),
                budget_bytes: config.twin.memory_budget_bytes,
            });
            return Err(err);
        }
    };

    // 4. Backend discovery + deterministic selection.
    let mut registry = Registry::with_native();
    if let Some(bridge) = &config.bridge {
        match probe_capabilities(bridge) {
            Ok(caps) => {
                registry.ingest_capabilities(&caps);
                notes.push(format!(
                    "capability probe ok; operational_backends={}; import_errors={}",
                    caps.get("operational_backends")
                        .map(|v| v.to_string())
                        .unwrap_or_default(),
                    caps.get("import_errors")
                        .map(|v| v.to_string())
                        .unwrap_or_default()
                ));
            }
            Err(e) => notes.push(format!("capability probe failed, native-only: {e}")),
        }
    } else {
        notes.push("no Python bridge configured; native-only execution".into());
    }
    let policy = SelectionPolicy::default();
    let exec_sel = select(
        &registry,
        &policy,
        &ExecutionRequirements {
            n_qubits: n,
            needs_gradient: false,
            needs_exact: true,
        },
    )
    .expect("native always available");
    let grad_sel = select(
        &registry,
        &policy,
        &ExecutionRequirements {
            n_qubits: n,
            needs_gradient: true,
            needs_exact: true,
        },
    )
    .expect("native always available");

    // 5. Native QAOA variational optimization with live telemetry.
    let native_backend = StatevectorBackend;
    let qaoa = Qaoa {
        depth: config.qaoa_depth,
        grid_steps: 24,
        refine_iters: 300,
        method: VariationalMethod::NelderMead,
    };
    let qaoa_res = {
        let mut obs = EmittingObserver {
            emit,
            ising: &ising,
        };
        qaoa.run(&ising, &native_backend, &mut obs)?
    };
    let (gammas, betas) = {
        let d = config.qaoa_depth;
        (
            qaoa_res.best_params[..d].to_vec(),
            qaoa_res.best_params[d..].to_vec(),
        )
    };

    // 6. Canonical parameterized circuit at the optimum.
    let final_circuit = qaoa.ansatz_circuit(&ising, &qaoa_res.best_params);
    emit(EventPayload::CircuitDefined {
        circuit: final_circuit.clone(),
    });

    // 7. Execute across native + all available framework backends.
    let native_exec = NativeExecutor::default();
    let native_outcome = native_exec.run(&final_circuit, Some(&ising))?;
    let native_sv = native_outcome
        .statevector
        .clone()
        .expect("native statevector");
    let native_expectation = native_outcome.expectation.expect("native expectation");
    emit_provenance(emit, &native_outcome.provenance, "rust.statevector");

    let mut executions = vec![BackendExecutionRecord {
        backend_id: "rust.statevector".into(),
        framework: "rust".into(),
        ok: true,
        expectation: Some(native_expectation),
        fidelity_vs_native: Some(1.0),
        device: native_outcome.provenance.device.clone(),
        note: "independent native reference".into(),
    }];

    let mut min_fidelity = 1.0f64;
    let mut max_expectation_dev = 0.0f64;

    if let Some(bridge) = &config.bridge {
        for id in registry.available_ids() {
            if id == "rust.statevector" {
                continue;
            }
            let exec = SubprocessExecutor::new(&id, bridge.clone());
            match exec.run(&final_circuit, Some(&ising)) {
                Ok(out) => {
                    let is_exact = out.provenance.exact;
                    let fid = out
                        .statevector
                        .as_ref()
                        .map(|sv| state_fidelity(&native_sv, sv));
                    // Only exact (double-precision) backends count toward the
                    // strict consistency verdict; single-precision backends
                    // (e.g. qsim) are recorded but reported separately.
                    if let Some(f) = fid {
                        if is_exact {
                            min_fidelity = min_fidelity.min(f);
                        } else {
                            notes.push(format!("{id} single-precision fidelity {f:.9}"));
                        }
                    }
                    if let Some(e) = out.expectation {
                        let dev = (e - native_expectation).abs();
                        if is_exact {
                            max_expectation_dev = max_expectation_dev.max(dev);
                        } else {
                            notes.push(format!("{id} single-precision ⟨H⟩ deviation {dev:.2e}"));
                        }
                    }
                    emit_provenance(emit, &out.provenance, &id);
                    // Publish this framework's ACTUAL probabilities (identified by provenance).
                    if let Some(probs) = out.probabilities.clone() {
                        emit(EventPayload::BasisProbabilities {
                            probabilities: probs,
                        });
                    }
                    let note = if out.provenance.exact {
                        "exact".into()
                    } else {
                        "single-precision / sampled".into()
                    };
                    executions.push(BackendExecutionRecord {
                        backend_id: id.clone(),
                        framework: out.framework.clone(),
                        ok: true,
                        expectation: out.expectation,
                        fidelity_vs_native: fid,
                        device: out.provenance.device.clone(),
                        note,
                    });
                }
                Err(e) => {
                    executions.push(BackendExecutionRecord {
                        backend_id: id.clone(),
                        framework: id.split('.').next().unwrap_or("").into(),
                        ok: false,
                        expectation: None,
                        fidelity_vs_native: None,
                        device: String::new(),
                        note: format!("error: {e}"),
                    });
                    notes.push(format!("backend {id} failed: {e}"));
                }
            }
        }
    }

    // 8-9-11. Gradients: native + PennyLane, compared.
    let (nat_val, nat_grad) =
        native_exec.qaoa_gradient(&ising, &gammas, &betas, "parameter_shift")?;
    let final_grad_norm = atlas_algorithms::gradient_norm(&nat_grad);
    let mut gradients = vec![GradientRecord {
        backend_id: "rust.statevector".into(),
        diff_method: "parameter_shift".into(),
        value: nat_val,
        gradient: nat_grad.clone(),
        max_abs_diff_vs_native: Some(0.0),
    }];
    let mut max_gradient_dev: Option<f64> = None;
    if let Some(bridge) = &config.bridge {
        if grad_sel.backend_id.starts_with("pennylane.") {
            let pexec = SubprocessExecutor::new(&grad_sel.backend_id, bridge.clone());
            match pexec.qaoa_gradient(&ising, &gammas, &betas, &config.diff_method) {
                Ok((pv, pg)) => {
                    let dev = nat_grad
                        .iter()
                        .zip(pg.iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0, f64::max);
                    max_gradient_dev = Some(dev);
                    gradients.push(GradientRecord {
                        backend_id: grad_sel.backend_id.clone(),
                        diff_method: config.diff_method.clone(),
                        value: pv,
                        gradient: pg,
                        max_abs_diff_vs_native: Some(dev),
                    });
                }
                Err(e) => notes.push(format!("pennylane gradient failed: {e}")),
            }
        }
    }

    // 12. Final-state telemetry (native, exact).
    {
        let sv = StateVector::from_amplitudes(native_sv.clone())?;
        let mut obs_emit = |p: EventPayload| emit(p);
        obs_emit(EventPayload::HamiltonianExpectation {
            value: native_expectation,
        });
        obs_emit(EventPayload::EntanglementMetrics {
            partition: vec![0],
            entropy_bits: extract::entanglement_entropy(&sv, &[0]),
        });
    }

    // 10/13. Reconstruct + verify candidates.
    let probabilities: Vec<f64> = native_sv.iter().map(|a| a.norm_sqr()).collect();
    let project = |ext: &[bool]| encoding.project(ext);
    let mut indexed: Vec<(usize, f64)> = probabilities.iter().copied().enumerate().collect();
    indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

    let argmax_candidate = make_candidate(
        workload,
        &problem,
        &project,
        &qubo,
        indexed[0].0,
        n,
        indexed[0].1,
    );
    let top_candidates: Vec<Candidate> = indexed
        .iter()
        .take(8)
        .map(|&(idx, p)| make_candidate(workload, &problem, &project, &qubo, idx, n, p))
        .collect();
    let recommendation = top_candidates
        .iter()
        .filter(|c| c.feasible)
        .max_by(|a, b| a.utility.partial_cmp(&b.utility).unwrap())
        .cloned();

    // Independent classical reference (brute force over the QUBO).
    let classical = BruteForce::default().solve(&qubo)?;
    let classical_selection = encoding.project(&classical.assignment);
    let classical_names: Vec<String> = workload
        .items
        .iter()
        .zip(classical_selection.iter())
        .filter(|(_, &s)| s)
        .map(|(it, _)| it.name.clone())
        .collect();
    let classical_reference = ClassicalReference {
        utility: workload.total_utility(&classical_selection),
        memory_used: workload.memory_used(&classical_selection),
        feasible: problem.feasibility(&classical_selection, TOL).feasible,
        selected_names: classical_names,
        qubo_energy: classical.energy,
        selection: classical_selection,
    };

    let matches_classical_utility = recommendation
        .as_ref()
        .map(|r| (r.utility - classical_reference.utility).abs() < 1e-6)
        .unwrap_or(false);
    if !matches_classical_utility {
        notes.push(format!(
            "QAOA depth {} recommendation utility {:?} differs from classical optimum {}; QAOA is heuristic at low depth",
            config.qaoa_depth,
            recommendation.as_ref().map(|r| r.utility),
            classical_reference.utility
        ));
    }

    // Consistency verdict over *exact* (double-precision) backends. Exact
    // simulators must agree to tight tolerance; single-precision deviations are
    // noted separately and do not fail the verdict.
    let fidelity_ok = min_fidelity > 1.0 - 1e-9;
    let expectation_ok = max_expectation_dev < 1e-9;
    let gradient_ok = max_gradient_dev.map(|d| d < 1e-6).unwrap_or(true);
    let all_consistent = fidelity_ok && expectation_ok && gradient_ok;

    let verification = CrossFrameworkVerification {
        executions,
        gradients,
        min_fidelity,
        max_expectation_dev,
        max_gradient_dev,
        all_consistent,
    };

    // Final provenance marker.
    emit(EventPayload::Provenance(ExecutionProvenance {
        simulated: true,
        physical: false,
        backend: exec_sel.backend_id.clone(),
    }));

    Ok(WorkloadReport {
        num_items: workload.num_items(),
        num_qubo_vars: n,
        penalty: encoding.penalty,
        statevector_bytes: estimate.statevector_bytes,
        selected_backend: exec_sel.backend_id,
        selection_rationale: exec_sel.rationale,
        available_backends: registry.available_ids(),
        qaoa_depth: config.qaoa_depth,
        best_params: qaoa_res.best_params,
        best_expectation: qaoa_res.best_expectation,
        qaoa_iterations: qaoa_res.convergence.len(),
        native_diff_method: "parameter_shift".into(),
        final_grad_norm,
        verification,
        recommendation,
        argmax_candidate,
        top_candidates,
        classical_reference,
        matches_classical_utility,
        notes,
    })
}
