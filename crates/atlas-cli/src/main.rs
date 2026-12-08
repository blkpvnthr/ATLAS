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
