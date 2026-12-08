//! Live operational integration tests for the Python bridge.
//!
//! These spawn the real Python worker and execute circuits through Qiskit,
//! Cirq, and PennyLane. They are **operational integration tests** (distinct
//! from standalone scientific verification): they prove the Rust runtime can
//! select and invoke framework backends during execution.
//!
//! They are gated behind the `ATLAS_BRIDGE_PYTHON` and `ATLAS_BRIDGE_DIR`
//! environment variables so the default `cargo test` run stays hermetic (no
//! Python dependency). Set both to run them, e.g.:
//!
//! ```bash
//! ATLAS_BRIDGE_PYTHON="$PWD/.venv/bin/python" \
//! ATLAS_BRIDGE_DIR="$PWD/python" \
//! cargo test -p atlas-interop --test bridge_live -- --nocapture
//! ```

use std::path::PathBuf;
use std::time::Duration;

use atlas_interop::{
    executor::probe_capabilities, state_fidelity, BridgeConfig, NativeExecutor, QuantumExecutor,
    SubprocessExecutor,
};
use atlas_opt::{qubo_to_ising, Qubo};
use atlas_quantum::{Circuit, Gate};

fn config() -> Option<BridgeConfig> {
    let python = std::env::var("ATLAS_BRIDGE_PYTHON").ok()?;
    let dir = std::env::var("ATLAS_BRIDGE_DIR").ok()?;
    Some(BridgeConfig {
        python_exe: PathBuf::from(python),
        bridge_dir: PathBuf::from(dir),
        timeout: Duration::from_secs(60),
    })
}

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

#[test]
fn capabilities_report_operational_backends() {
    let Some(cfg) = config() else {
        eprintln!("skipping: ATLAS_BRIDGE_PYTHON/ATLAS_BRIDGE_DIR not set");
        return;
    };
    let caps = probe_capabilities(&cfg).expect("capabilities probe");
    let ops = caps
        .get("operational_backends")
        .expect("operational_backends");
    eprintln!("operational backends: {ops}");
    assert_eq!(caps.get("ok").and_then(|v| v.as_bool()), Some(true));
}

#[test]
fn qiskit_cirq_pennylane_match_native_statevector() {
    let Some(cfg) = config() else {
        eprintln!("skipping: bridge env not set");
        return;
    };
    let circuit = bell();
    let native = NativeExecutor::default();
    let native_sv = native.run(&circuit, None).unwrap().statevector.unwrap();

    for backend in [
        "qiskit.aer",
        "cirq.simulator",
        "cirq.qsim",
        "pennylane.default_qubit",
        "pennylane.lightning_qubit",
    ] {
        let exec = SubprocessExecutor::new(backend, cfg.clone());
        let out = exec
            .run(&circuit, None)
            .unwrap_or_else(|e| panic!("{backend}: {e}"));
        let sv = out.statevector.expect("statevector");
        let fid = state_fidelity(&native_sv, &sv);
        eprintln!("{backend:28} fidelity vs native = {fid:.12}");
        // qsim uses single precision internally; allow a looser bound there.
        let tol = if backend == "cirq.qsim" { 1e-6 } else { 1e-9 };
        assert!((fid - 1.0).abs() < tol, "{backend} fidelity {fid}");
    }
}

#[test]
fn pennylane_gradient_matches_native_rust_gradient() {
    let Some(cfg) = config() else {
        eprintln!("skipping: bridge env not set");
        return;
    };
    // Ferromagnet J=-1; compare PennyLane parameter-shift grad to Rust.
    let mut q = Qubo::zeros(2);
    q.add_quadratic(0, 1, 0.0).unwrap(); // ensure 2 vars
    let mut ising = qubo_to_ising(&q);
    ising.j.insert((0, 1), -1.0);

    let gammas = vec![0.3];
    let betas = vec![0.7];

    let native = NativeExecutor::default();
    let (nv, ng) = native
        .qaoa_gradient(&ising, &gammas, &betas, "parameter_shift")
        .unwrap();

    let pl = SubprocessExecutor::new("pennylane.default_qubit", cfg);
    let (pv, pg) = pl
        .qaoa_gradient(&ising, &gammas, &betas, "parameter-shift")
        .unwrap();

    eprintln!("native value={nv:.10} grad={ng:?}");
    eprintln!("pennylane value={pv:.10} grad={pg:?}");
    assert!((nv - pv).abs() < 1e-7, "objective mismatch: {nv} vs {pv}");
    assert_eq!(ng.len(), pg.len());
    for (a, b) in ng.iter().zip(pg.iter()) {
        assert!((a - b).abs() < 1e-6, "gradient mismatch: {a} vs {b}");
    }
}

#[test]
fn qft_and_qpe_execute_cross_framework() {
    let Some(cfg) = config() else {
        eprintln!("skipping: bridge env not set");
        return;
    };
    use atlas_algorithms::{qft::qft_circuit, qpe::qpe_circuit};

    // QFT(3) and a QPE circuit (phi=0.625, t=3) should match native on every
    // framework that supports the controlled-phase gate.
    let circuits = [("qft3", qft_circuit(3)), ("qpe", qpe_circuit(3, 0.625))];
    let native = NativeExecutor::default();
    for (name, circ) in circuits {
        let native_sv = native.run(&circ, None).unwrap().statevector.unwrap();
        for backend in [
            "qiskit.aer",
            "cirq.simulator",
            "pennylane.default_qubit",
            "pennylane.lightning_qubit",
        ] {
            let exec = SubprocessExecutor::new(backend, cfg.clone());
            let out = exec
                .run(&circ, None)
                .unwrap_or_else(|e| panic!("{name}/{backend}: {e}"));
            let sv = out.statevector.expect("statevector");
            let fid = state_fidelity(&native_sv, &sv);
            eprintln!("{name:6} {backend:28} fidelity={fid:.12}");
            assert!((fid - 1.0).abs() < 1e-9, "{name}/{backend} fidelity {fid}");
        }
    }
}

#[test]
fn grover_general_executes_cross_framework() {
    let Some(cfg) = config() else {
        eprintln!("skipping: bridge env not set");
        return;
    };
    use atlas_algorithms::grover::{
        grover_circuit_general, grover_search, optimal_iterations, search_marginal,
    };
    use atlas_quantum::StateVector;

    // n=4 Grover via ancilla-assisted MCZ (6 qubits total) on each framework;
    // the search-qubit marginal must match the native reference.
    let n = 4;
    let marked = 10usize;
    let k = optimal_iterations(n, 1);
    let native = grover_search(n, &[marked], k);
    let (circ, _anc) = grover_circuit_general(n, marked, k);
    for backend in ["qiskit.aer", "cirq.simulator", "pennylane.default_qubit"] {
        let exec = SubprocessExecutor::new(backend, cfg.clone());
        let out = exec
            .run(&circ, None)
            .unwrap_or_else(|e| panic!("{backend}: {e}"));
        let sv = StateVector::from_amplitudes(out.statevector.unwrap()).unwrap();
        let marg = search_marginal(&sv, n);
        let dev = native
            .probabilities
            .iter()
            .zip(marg.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        eprintln!("grover n=4 {backend:28} max|Δ| vs native = {dev:.2e}");
        assert!(dev < 1e-7, "{backend} grover marginal dev {dev}");
    }
}

#[test]
fn pennylane_adjoint_matches_parameter_shift_and_native() {
    let Some(cfg) = config() else {
        eprintln!("skipping: bridge env not set");
        return;
    };
    use atlas_opt::{qubo_to_ising, Qubo};
    let mut q = Qubo::zeros(2);
    q.add_quadratic(0, 1, 0.0).unwrap();
    let mut ising = qubo_to_ising(&q);
    ising.j.insert((0, 1), -1.0);
    let (g, b) = (vec![0.3], vec![0.7]);

    let native = NativeExecutor::default();
    let (_nv, ng) = native
        .qaoa_gradient(&ising, &g, &b, "parameter_shift")
        .unwrap();

    let pl = SubprocessExecutor::new("pennylane.default_qubit", cfg);
    let (_pv_ps, pg_ps) = pl.qaoa_gradient(&ising, &g, &b, "parameter-shift").unwrap();
    let (_pv_adj, pg_adj) = pl.qaoa_gradient(&ising, &g, &b, "adjoint").unwrap();

    for ((n_, ps), adj) in ng.iter().zip(pg_ps.iter()).zip(pg_adj.iter()) {
        eprintln!("native={n_:.10} ps={ps:.10} adjoint={adj:.10}");
        assert!((n_ - ps).abs() < 1e-6, "param-shift vs native");
        assert!((n_ - adj).abs() < 1e-6, "adjoint vs native");
        assert!((ps - adj).abs() < 1e-6, "adjoint vs param-shift");
    }
}

#[test]
fn persistent_worker_warm_execution_and_per_backend_latency() {
    let Some(cfg) = config() else {
        eprintln!("skipping: bridge env not set");
        return;
    };
    use atlas_algorithms::qft::qft_circuit;
    use atlas_interop::PersistentWorker;
    use std::time::Instant;

    let circ = qft_circuit(5);
    let native = NativeExecutor::default()
        .run(&circ, None)
        .unwrap()
        .statevector
        .unwrap();

    let mut worker = PersistentWorker::spawn(cfg).expect("spawn persistent worker");
    assert!(worker.is_healthy());

    for backend in [
        "qiskit.aer",
        "cirq.simulator",
        "pennylane.default_qubit",
        "pennylane.lightning_qubit",
    ] {
        // Cold (first call on this backend) vs warm (subsequent) latency.
        let t0 = Instant::now();
        let first = worker.run(backend, &circ, None).unwrap();
        let cold = t0.elapsed().as_secs_f64() * 1000.0;
        let mut warm_total = 0.0;
        let reps = 5;
        for _ in 0..reps {
            let t = Instant::now();
            let _ = worker.run(backend, &circ, None).unwrap();
            warm_total += t.elapsed().as_secs_f64() * 1000.0;
        }
        let warm = warm_total / reps as f64;
        let fid = state_fidelity(&native, &first.statevector.unwrap());
        eprintln!("{backend:28} cold={cold:7.2}ms warm={warm:7.3}ms fidelity={fid:.12}");
        assert!((fid - 1.0).abs() < 1e-9, "{backend} fidelity {fid}");
    }
    assert!(worker.is_healthy());
    worker.shutdown();
}

#[test]
fn worker_pool_concurrent_real_frameworks() {
    let Some(cfg) = config() else {
        eprintln!("skipping: bridge env not set");
        return;
    };
    use atlas_algorithms::qft::qft_circuit;
    use atlas_interop::{protocol::ExecutionRequest, WorkerPool};
    use std::sync::Arc;

    // Pool of 3 persistent workers (each a warm process), bounded queue.
    let cfg2 = cfg.clone();
    let pool = WorkerPool::new(3, 4, move || {
        atlas_interop::PersistentWorker::spawn(cfg2.clone())
    })
    .expect("pool");
    let pool = Arc::new(pool);

    let circ = qft_circuit(4);
    let backends = [
        "qiskit.aer",
        "cirq.simulator",
        "pennylane.default_qubit",
        "pennylane.lightning_qubit",
    ];
    // Submit 12 concurrent statevector requests spread across frameworks.
    let mut handles = Vec::new();
    for i in 0..12 {
        let p = Arc::clone(&pool);
        let backend = backends[i % backends.len()].to_string();
        let c = circ.clone();
        handles.push(std::thread::spawn(move || {
            let req = ExecutionRequest::statevector(&backend, c, None);
            let resp = p.submit(req).expect("submit");
            (backend, resp.ok, resp.statevector.is_some())
        }));
    }
    let mut ok_count = 0;
    for h in handles {
        let (backend, ok, has_sv) = h.join().unwrap();
        assert!(ok && has_sv, "{backend} concurrent execution failed");
        ok_count += 1;
    }
    assert_eq!(
        ok_count, 12,
        "all concurrent real-framework jobs must succeed"
    );
    eprintln!("worker pool: 12 concurrent jobs across 4 frameworks via 3 persistent workers — OK");
}
