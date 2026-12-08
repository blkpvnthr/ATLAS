//! ATLAS command-line runner.
//!
//! Executes the end-to-end constrained-memory-allocation workload, driving the
//! asynchronous bounded telemetry bus (consumer in the Tokio runtime, workload on
//! a blocking thread with genuine backpressure), persisting a complete scientific
//! provenance package, demonstrating deterministic replay, and emitting the
//! Q-sphere visualization harness from real amplitude frames.

mod algorithms_demo;
mod meta_demo;
mod resource_demo;
mod viz;

use std::path::{Path, PathBuf};
use std::time::Duration;

use atlas_experiment::{
    read_jsonl, replay_equivalent, write_jsonl, ExperimentMetadata, ExperimentRecord,
};
use atlas_interop::BridgeConfig;
use atlas_observatory::{
    event::EventPayload, CancelToken, ClockMode, ObservatoryEvent, TelemetryBus,
};
use atlas_workload::{run_workload, MemoryAllocationWorkload, WorkloadConfig, WorkloadReport};

use viz::{VizData, VizFrame};

struct Args {
    depth: usize,
    native_only: bool,
    out: PathBuf,
    python: Option<PathBuf>,
    bridge_dir: Option<PathBuf>,
}

fn parse_args() -> Args {
    let mut a = Args {
        depth: 2,
        native_only: false,
        out: PathBuf::from("artifacts"),
        python: None,
        bridge_dir: None,
    };
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--depth" => a.depth = it.next().and_then(|v| v.parse().ok()).unwrap_or(2),
            "--native-only" => a.native_only = true,
            "--out" => a.out = it.next().map(PathBuf::from).unwrap_or(a.out),
            "--python" => a.python = it.next().map(PathBuf::from),
            "--bridge-dir" => a.bridge_dir = it.next().map(PathBuf::from),
            _ => {}
        }
    }
    a
}

/// Detects the Python bridge: explicit flags, then env vars, then the local
/// `.venv` + `python/` layout.
fn detect_bridge(args: &Args) -> Option<BridgeConfig> {
    if args.native_only {
        return None;
    }
    let python = args
        .python
        .clone()
        .or_else(|| std::env::var("ATLAS_BRIDGE_PYTHON").ok().map(PathBuf::from))
        .or_else(|| {
            let p = PathBuf::from(".venv/bin/python");
            p.exists().then_some(p)
        })?;
    let bridge_dir = args
        .bridge_dir
        .clone()
        .or_else(|| std::env::var("ATLAS_BRIDGE_DIR").ok().map(PathBuf::from))
        .or_else(|| {
            let p = PathBuf::from("python");
            p.exists().then_some(p)
        })?;
    if python.exists() && bridge_dir.exists() {
        // The worker runs with current_dir=bridge_dir, so relative paths would
        // resolve against the wrong directory — make them absolute. Crucially we
        // must NOT resolve the python symlink (std::fs::canonicalize would): a
        // venv's `python` is a symlink to the base interpreter, and resolving it
        // bypasses venv activation, losing the venv's site-packages. `absolute`
        // makes the path absolute *lexically*, preserving the symlink.
        let python = std::path::absolute(&python).unwrap_or(python);
        let bridge_dir = std::fs::canonicalize(&bridge_dir).unwrap_or(bridge_dir);
        Some(BridgeConfig {
            python_exe: python,
            bridge_dir,
            timeout: Duration::from_secs(90),
        })
    } else {
        None
    }
}

fn build_viz(report: &WorkloadReport, events: &[ObservatoryEvent]) -> VizData {
    let mut frames: Vec<VizFrame> = Vec::new();
    let mut n_qubits = report.num_qubo_vars;
    let mut cur: Option<VizFrame> = None;
    let mut layer = 0usize;
    for ev in events {
        match &ev.payload {
            EventPayload::Amplitudes { real, imag, .. } => {
                if let Some(f) = cur.take() {
                    frames.push(f);
                }
                if !real.is_empty() {
                    n_qubits = (real.len() as u64).trailing_zeros() as usize;
                }
                cur = Some(VizFrame {
                    layer,
                    real: real.clone(),
                    imag: imag.clone(),
                    entropy_bits: 0.0,
                    expectation: 0.0,
                });
                layer += 1;
            }
            EventPayload::EntanglementMetrics { entropy_bits, .. } => {
                if let Some(f) = cur.as_mut() {
                    f.entropy_bits = *entropy_bits;
                }
            }
            EventPayload::HamiltonianExpectation { value } => {
                if let Some(f) = cur.as_mut() {
                    f.expectation = *value;
                }
            }
            _ => {}
        }
    }
    if let Some(f) = cur.take() {
        frames.push(f);
    }
    VizData {
        n_qubits,
        frames,
        selected_backend: report.selected_backend.clone(),
        backends: report.available_backends.clone(),
    }
}

fn print_summary(report: &WorkloadReport, out: &Path, replay_ok: bool) {
    println!("\n==================== ATLAS workload report ====================");
    println!(
        "items: {}   QUBO vars (items+slack): {}   penalty: {:.2}",
        report.num_items, report.num_qubo_vars, report.penalty
    );
    println!("statevector memory: {} bytes", report.statevector_bytes);
    println!("selected backend: {}", report.selected_backend);
    println!("  rationale: {}", report.selection_rationale);
    println!(
        "operational backends: {}",
        report.available_backends.join(", ")
    );
    println!(
        "\nQAOA depth {}  iterations {}  ⟨H_C⟩={:.6}  final |∇|={:.3e}",
        report.qaoa_depth, report.qaoa_iterations, report.best_expectation, report.final_grad_norm
    );

    println!("\n-- cross-framework execution (vs native statevector) --");
    println!(
        "  {:<28} {:>10} {:>16} {:>8}  note",
        "backend", "⟨H⟩", "fidelity", "ok"
    );
    for e in &report.verification.executions {
        let exp = e
            .expectation
            .map(|v| format!("{v:.6}"))
            .unwrap_or_else(|| "-".into());
        let fid = e
            .fidelity_vs_native
            .map(|v| format!("{v:.12}"))
            .unwrap_or_else(|| "-".into());
        println!(
            "  {:<28} {:>10} {:>16} {:>8}  {}",
            e.backend_id, exp, fid, e.ok, e.note
        );
    }
    println!(
        "  min fidelity: {:.12}   max ⟨H⟩ dev: {:.2e}",
        report.verification.min_fidelity, report.verification.max_expectation_dev
    );

    println!("\n-- gradients --");
    for g in &report.verification.gradients {
        let dev = g
            .max_abs_diff_vs_native
            .map(|d| format!("{d:.2e}"))
            .unwrap_or_else(|| "-".into());
        println!(
            "  {:<28} method={:<16} value={:.6} max|Δ|vs native={}",
            g.backend_id, g.diff_method, g.value, dev
        );
    }
    if let Some(d) = report.verification.max_gradient_dev {
        println!("  PennyLane vs native max gradient deviation: {d:.2e}");
    }
    println!(
        "  cross-framework consistent: {}",
        report.verification.all_consistent
    );

    println!("\n-- solution reconstruction --");
    if let Some(r) = &report.recommendation {
        println!(
            "  ATLAS recommendation (best feasible): {:?}",
            r.selected_names
        );
        println!(
            "    memory {}/{}  utility {:.1}  feasible {}  P={:.4}",
            r.memory_used,
            report.classical_reference.memory_used.max(r.memory_used),
            r.utility,
            r.feasible,
            r.probability
        );
    }
    println!(
        "  argmax candidate: {:?} feasible={} utility={:.1}",
        report.argmax_candidate.selected_names,
        report.argmax_candidate.feasible,
        report.argmax_candidate.utility
    );
    println!(
        "  classical optimum: {:?}  utility {:.1}  memory {}  feasible {}",
        report.classical_reference.selected_names,
        report.classical_reference.utility,
        report.classical_reference.memory_used,
        report.classical_reference.feasible
    );
    println!(
        "  QAOA recommendation matches classical utility: {}",
        report.matches_classical_utility
    );

    if !report.notes.is_empty() {
        println!("\n-- notes (honesty log) --");
        for n in &report.notes {
            println!("  • {n}");
        }
    }

    println!("\n-- artifacts --");
    println!("  {}", out.join("events.jsonl").display());
    println!("  {}", out.join("experiment.json").display());
    println!("  {}", out.join("report.json").display());
    println!("  {}", out.join("qsphere.html").display());
    println!("deterministic replay verified: {replay_ok}");
    println!("===============================================================\n");
}

fn run_algorithms_demo(out: &Path) -> Result<(), Box<dyn std::error::Error>> {
    println!("[atlas] Running M4 multi-algorithm demonstration (native reference)...");
    let demos = algorithms_demo::run_all();
    std::fs::create_dir_all(out)?;
    let json = serde_json::to_string(&demos)?;
    std::fs::write(
        out.join("algorithms.json"),
        serde_json::to_string_pretty(&demos)?,
    )?;
    std::fs::write(
        out.join("algorithms_qsphere.html"),
        viz::render_multi_html(&json),
    )?;
    println!("\n==================== ATLAS M4 algorithm demonstration ====================");
    for d in &demos {
        println!(
            "  {:<12} [{:<20}] n={}  — {}",
            d.id, d.viz_profile, d.n_qubits, d.validation
        );
    }
    println!("\n-- artifacts --");
    println!("  {}", out.join("algorithms.json").display());
    println!("  {}", out.join("algorithms_qsphere.html").display());
    println!("==========================================================================\n");
    Ok(())
}

fn run_verify(out: &Path) -> Result<(), Box<dyn std::error::Error>> {
    use atlas_verify::{
        local_verify, ClaimsRegistry, EvidenceBuilder, Maturity, StrixAssessment, Verdict,
    };
    let registry = ClaimsRegistry::standard();
    let strix = StrixAssessment::current();
    println!("[atlas] M9 scientific verification demonstration\n");
    println!(
        "  claims: {} total ({} internally-verified, {} scaffolded)\n",
        registry.claims.len(),
        registry.count(Maturity::InternallyVerified),
        registry.count(Maturity::Scaffolded)
    );
    println!(
        "  {:<22} {:<16} {:<22} reference method",
        "claim", "kind", "local verdict"
    );
    let mut verdicts = Vec::new();
    for (i, claim) in registry.claims.iter().enumerate() {
        // Package the claim's reference + reproduction as (demonstration) evidence.
        let pkg = EvidenceBuilder::new(&claim.id, i as u64)
            .artifact("statement.txt", claim.statement.as_bytes())
            .artifact("reference_method.txt", claim.reference_method.as_bytes())
            .artifact("acceptance.txt", claim.acceptance.as_bytes())
            .artifact("reproduce.txt", claim.reproduce.as_bytes())
            .build();
        let v = local_verify(claim, &pkg);
        println!(
            "  {:<22} {:<16} {:<22} {}",
            claim.id,
            format!("{:?}", claim.kind),
            format!("{:?}", v.verdict),
            claim.reference_method.chars().take(44).collect::<String>()
        );
        verdicts.push((claim.clone(), pkg, v));
    }
    let verified = verdicts
        .iter()
        .filter(|(_, _, v)| v.verdict == Verdict::Verified)
        .count();
    let insufficient = verdicts
        .iter()
        .filter(|(_, _, v)| v.verdict == Verdict::InsufficientEvidence)
        .count();
    println!("\n  local-harness summary: {verified} VERIFIED, {insufficient} INSUFFICIENT_EVIDENCE (scaffolded)");
    println!(
        "  STRIX independent verification: {:?} — {}",
        strix.status, strix.note
    );
    println!("  NOTE: local-harness verdicts are internal ATLAS qualification, NOT independent STRIX/GLACIAL verification.");

    std::fs::create_dir_all(out)?;
    std::fs::write(
        out.join("claims_registry.json"),
        serde_json::to_string_pretty(&registry)?,
    )?;
    let verdict_list: Vec<_> = verdicts.iter().map(|(_, pkg, v)| serde_json::json!({
        "claim": v.claim_id, "verdict": format!("{:?}", v.verdict), "evaluator": format!("{:?}", v.evaluator),
        "evidence_content_hash": pkg.content_hash, "integrity_ok": pkg.verify_integrity(),
    })).collect();
    std::fs::write(
        out.join("verification_report.json"),
        serde_json::to_string_pretty(&serde_json::json!({
            "strix_status": format!("{:?}", strix.status),
            "verdicts": verdict_list,
        }))?,
    )?;
    println!(
        "\n-- artifacts --\n  {}\n  {}",
        out.join("claims_registry.json").display(),
        out.join("verification_report.json").display()
    );
    Ok(())
}

fn run_hardware(out: &Path) -> Result<(), Box<dyn std::error::Error>> {
    use atlas_quantum::{accel::execute_parallel, Circuit, Gate, StateVector};
    use atlas_sim::detect_hardware;
    use atlas_sim::representation::{select_representation, RepresentationRequirements};
    use std::time::Instant;

    let hw = detect_hardware(vec![
        "rust.statevector".into(),
        "qiskit.aer".into(),
        "cirq.qsim".into(),
        "pennylane.lightning_qubit".into(),
    ]);
    println!("[atlas] M8 hardware capability profile\n");
    println!(
        "  arch={} os={} logical_cores={}",
        hw.arch, hw.os, hw.logical_cores
    );
    println!("  NEON={:?}  AVX2={:?}", hw.neon, hw.avx2);
    println!(
        "  total_memory={}",
        hw.total_memory_bytes
            .map(|b| format!("{:.1} GiB", b as f64 / (1u64 << 30) as f64))
            .unwrap_or_else(|| "unavailable".into())
    );
    println!(
        "  Metal(GPU)={:?}  unified_memory={:?}",
        hw.metal, hw.unified_memory
    );

    println!("\n  representation selection:");
    for (label, req) in [
        (
            "12q exact",
            RepresentationRequirements {
                n_qubits: 12,
                needs_noise: false,
                needs_full_state: true,
                memory_budget: 256 << 20,
                allow_degradation: false,
            },
        ),
        (
            "6q noisy",
            RepresentationRequirements {
                n_qubits: 6,
                needs_noise: true,
                needs_full_state: false,
                memory_budget: 256 << 20,
                allow_degradation: false,
            },
        ),
        (
            "30q exact (over budget)",
            RepresentationRequirements {
                n_qubits: 30,
                needs_noise: false,
                needs_full_state: true,
                memory_budget: 256 << 20,
                allow_degradation: false,
            },
        ),
    ] {
        let c = select_representation(&req);
        println!(
            "    {label:<26} → {:?}  ({})",
            c.representation, c.rationale
        );
    }

    // Scalar vs parallel statevector timing (M8.10 micro-comparison).
    let n = 18;
    let mut circ = Circuit::new(n);
    for q in 0..n {
        circ.push(Gate::H { q }).unwrap();
    }
    for _ in 0..4 {
        for q in 0..n {
            circ.push(Gate::Rzz {
                q0: q,
                q1: (q + 1) % n,
                theta: 0.3,
            })
            .unwrap();
            circ.push(Gate::Rx { q, theta: 0.5 }).unwrap();
        }
    }
    let t0 = Instant::now();
    let scalar = StateVector::execute(&circ).unwrap();
    let scalar_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let t1 = Instant::now();
    let parallel = execute_parallel(&circ).unwrap();
    let parallel_ms = t1.elapsed().as_secs_f64() * 1000.0;
    // Overlap fidelity |⟨scalar|parallel⟩|² via real/imag accumulation.
    let (mut re, mut im) = (0.0f64, 0.0f64);
    for (a, b) in scalar.amps.iter().zip(parallel.amps.iter()) {
        re += a.re * b.re + a.im * b.im;
        im += a.re * b.im - a.im * b.re;
    }
    let fid = re * re + im * im;
    println!("\n  statevector {n}q: scalar {scalar_ms:.2} ms | parallel {parallel_ms:.2} ms | speedup {:.2}x | parity(fidelity) {fid:.12}", scalar_ms / parallel_ms.max(1e-9));

    std::fs::create_dir_all(out)?;
    std::fs::write(
        out.join("hardware_profile.json"),
        serde_json::to_string_pretty(&hw)?,
    )?;
    println!(
        "\n-- artifacts --\n  {}",
        out.join("hardware_profile.json").display()
    );
    Ok(())
}

fn run_providers(out: &Path) -> Result<(), Box<dyn std::error::Error>> {
    use atlas_provider::{readiness, standard_catalog, CostPolicy};
    let catalog = standard_catalog();
    let policy = CostPolicy::default();
    let report = readiness(&catalog, &policy);
    println!(
        "[atlas] Zero-cost quantum provider policy (max budget ${:.2})\n",
        policy.max_budget_usd
    );
    println!("  provider catalog:");
    for p in &catalog {
        let mark = if p.enabled {
            "✓ enabled "
        } else {
            "✗ disabled"
        };
        println!(
            "    {mark} {:<24} [{:?}] — {}",
            p.id, p.cost_class, p.status
        );
    }
    println!(
        "\n  authorized for execution (zero-cost): {}",
        report.authorized.join(", ")
    );
    println!("  rejected:");
    for (id, reason) in &report.rejected {
        println!("    {id:<20} → {reason}");
    }
    println!(
        "\n  physical hardware classified verified: {}",
        report.physical_verified
    );
    std::fs::create_dir_all(out)?;
    std::fs::write(
        out.join("providers.json"),
        serde_json::to_string_pretty(&report)?,
    )?;
    std::fs::write(
        out.join("provider_catalog.json"),
        serde_json::to_string_pretty(&catalog)?,
    )?;
    println!(
        "\n-- artifacts --\n  {}\n  {}",
        out.join("providers.json").display(),
        out.join("provider_catalog.json").display()
    );
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Subcommand: `atlas algorithms` runs the M4 multi-algorithm demonstration.
    if std::env::args().nth(1).as_deref() == Some("algorithms") {
        return run_algorithms_demo(Path::new("artifacts"));
    }
    // Subcommand: `atlas meta` runs the M5 autonomous-execution demonstration.
    if std::env::args().nth(1).as_deref() == Some("meta") {
        return meta_demo::run(Path::new("artifacts"));
    }
    // Subcommand: `atlas resource` runs the M6 resource-optimization cycle.
    if std::env::args().nth(1).as_deref() == Some("resource") {
        return resource_demo::run(Path::new("artifacts"));
    }
    // Subcommand: `atlas providers` shows the zero-cost policy + readiness.
    if std::env::args().nth(1).as_deref() == Some("providers") {
        return run_providers(Path::new("artifacts"));
    }
    // Subcommand: `atlas verify` runs the M9 scientific verification demonstration.
    if std::env::args().nth(1).as_deref() == Some("verify") {
        return run_verify(Path::new("artifacts"));
    }
    // Subcommand: `atlas hardware` shows the M8 hardware profile + representation
    // selection + a scalar-vs-parallel statevector timing.
    if std::env::args().nth(1).as_deref() == Some("hardware") {
        return run_hardware(Path::new("artifacts"));
    }

    let args = parse_args();
    let bridge = detect_bridge(&args);
    if bridge.is_some() {
        println!("[atlas] Python multi-framework bridge detected — enabling Qiskit/Cirq/PennyLane backends.");
    } else {
        println!("[atlas] No Python bridge — running native-only (Rust statevector).");
    }

    let workload = MemoryAllocationWorkload::demo();
    let config = WorkloadConfig {
        qaoa_depth: args.depth,
        bridge,
        diff_method: "parameter-shift".into(),
        ..Default::default()
    };

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;

    let (report, events): (WorkloadReport, Vec<ObservatoryEvent>) = rt.block_on(async move {
        let (tx, rx) = TelemetryBus::channel(512, ClockMode::Deterministic);
        let cancel = CancelToken::new();
        let consumer = tokio::spawn(rx.collect_until(cancel));

        let tx_worker = tx.clone();
        let w = workload.clone();
        let c = config.clone();
        let report = tokio::task::spawn_blocking(move || {
            let mut emit = |p: EventPayload| {
                let _ = tx_worker.blocking_emit(p);
            };
            run_workload(&w, &c, &mut emit)
        })
        .await
        .expect("workload task join")?;

        drop(tx); // close channel so the consumer terminates
        let events = consumer.await.expect("consumer join");
        Ok::<_, Box<dyn std::error::Error>>((report, events))
    })?;

    // Persist the scientific provenance package.
    std::fs::create_dir_all(&args.out)?;
    let events_path = args.out.join("events.jsonl");
    write_jsonl(&events_path, &events)?;

    let metadata = ExperimentMetadata {
        experiment_id: "atlas-memory-allocation-m3".into(),
        description: "Constrained computational memory allocation via QAOA across native Rust + Qiskit/Cirq/PennyLane".into(),
        seed: 0,
        engine_version: env!("CARGO_PKG_VERSION").to_string(),
        created_wall_clock_ns: None,
    };
    let record = ExperimentRecord::new(metadata, events.clone());
    record.save_json(&args.out.join("experiment.json"))?;

    std::fs::write(
        args.out.join("report.json"),
        serde_json::to_string_pretty(&report)?,
    )?;

    // Deterministic replay verification: reload and compare.
    let reloaded = read_jsonl(&events_path)?;
    let replay_ok = replay_equivalent(&events, &reloaded);
    if !replay_ok {
        eprintln!(
            "[atlas] replay mismatch: live={} reloaded={}",
            events.len(),
            reloaded.len()
        );
        for (i, (a, b)) in events.iter().zip(reloaded.iter()).enumerate() {
            if !a.replay_eq(b) {
                eprintln!("[atlas] first mismatch at index {i}:");
                eprintln!("  live:     {}", serde_json::to_string(a).unwrap());
                eprintln!("  reloaded: {}", serde_json::to_string(b).unwrap());
                break;
            }
        }
    }

    // Visualization harness.
    let vd = build_viz(&report, &events);
    std::fs::write(args.out.join("qsphere.html"), viz::render_html(&vd))?;

    print_summary(&report, &args.out, replay_ok);
    Ok(())
}
