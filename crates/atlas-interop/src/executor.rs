//! The canonical execution interface and its implementations.
//!
//! [`QuantumExecutor`] is the one interface the ATLAS runtime uses to run a
//! canonical circuit, regardless of whether the backend is the Rust-native
//! statevector simulator or an external framework (Qiskit/Cirq/PennyLane)
//! reached over the subprocess interop contract.

use std::io::{Read, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use atlas_algorithms::{Backend, Qaoa, StatevectorBackend};
use atlas_core::{AtlasError, Complex64, Result};
use atlas_opt::Ising;
use atlas_quantum::{Circuit, DiagonalHamiltonian};

use crate::protocol::{ExecutionRequest, ExecutionResponse, Provenance, RequestKind};

/// A normalized execution outcome produced by any backend.
#[derive(Debug, Clone)]
pub struct ExecutionOutcome {
    /// Backend id that produced this.
    pub backend_id: String,
    /// Framework name (`"rust"`, `"qiskit"`, `"cirq"`, `"pennylane"`).
    pub framework: String,
    /// Provenance descriptor.
    pub provenance: Provenance,
    /// Canonical (little-endian) statevector, if returned.
    pub statevector: Option<Vec<Complex64>>,
    /// Basis-state probabilities, if returned.
    pub probabilities: Option<Vec<f64>>,
    /// Hamiltonian expectation, if returned.
    pub expectation: Option<f64>,
    /// Gradient, if returned.
    pub gradient: Option<Vec<f64>>,
}

/// The canonical quantum execution interface.
pub trait QuantumExecutor {
    /// The backend id (e.g. `"rust.statevector"`).
    fn backend_id(&self) -> &str;

    /// The framework name.
    fn framework(&self) -> &str;

    /// Whether this backend can compute quantum gradients.
    fn supports_gradient(&self) -> bool;

    /// Executes a circuit, optionally computing a diagonal-Hamiltonian
    /// expectation.
    ///
    /// # Errors
    /// Backend-specific execution errors.
    fn run(&self, circuit: &Circuit, hamiltonian: Option<&Ising>) -> Result<ExecutionOutcome>;

    /// Computes a QAOA objective and gradient for the given angles.
    ///
    /// # Errors
    /// [`AtlasError::InvalidArgument`] if unsupported by this backend.
    fn qaoa_gradient(
        &self,
        ising: &Ising,
        gammas: &[f64],
        betas: &[f64],
        diff_method: &str,
    ) -> Result<(f64, Vec<f64>)>;
}

/// The Rust-native statevector executor (independent reference backend).
#[derive(Debug, Clone, Default)]
pub struct NativeExecutor {
    backend: StatevectorBackend,
}

impl QuantumExecutor for NativeExecutor {
    fn backend_id(&self) -> &str {
        "rust.statevector"
    }

    fn framework(&self) -> &str {
        "rust"
    }

    fn supports_gradient(&self) -> bool {
        true
    }

    fn run(&self, circuit: &Circuit, hamiltonian: Option<&Ising>) -> Result<ExecutionOutcome> {
        let sv = self.backend.execute(circuit)?;
        let probabilities: Vec<f64> = sv.amps.iter().map(|a| a.norm_sqr()).collect();
        let expectation = hamiltonian.map(|is| {
            let ham = DiagonalHamiltonian::from_ising(is.clone());
            ham.expectation(&sv)
        });
        let p = self.backend.provenance();
        Ok(ExecutionOutcome {
            backend_id: self.backend_id().to_string(),
            framework: self.framework().to_string(),
            provenance: Provenance {
                simulated: p.simulated,
                physical: p.physical,
                representation: p.representation,
                precision: p.precision,
                exact: p.exact,
                device: "rust-native".into(),
                diff_method: None,
            },
            statevector: Some(sv.amps),
            probabilities: Some(probabilities),
            expectation,
            gradient: None,
        })
    }

    fn qaoa_gradient(
        &self,
        ising: &Ising,
        gammas: &[f64],
        betas: &[f64],
        _diff_method: &str,
    ) -> Result<(f64, Vec<f64>)> {
        let depth = gammas.len();
        let qaoa = Qaoa {
            depth,
            ..Default::default()
        };
        let ham = DiagonalHamiltonian::from_ising(ising.clone());
        let mut params = Vec::with_capacity(2 * depth);
        params.extend_from_slice(gammas);
        params.extend_from_slice(betas);
        let circuit = {
            // Expectation at these params for the objective value.
            let mut c = Circuit::new(ising.n);
            for q in 0..ising.n {
                c.push(atlas_quantum::Gate::H { q }).expect("valid");
            }
            // Build full ansatz for a single expectation evaluation.
            for layer in 0..depth {
                let g = gammas[layer];
                for (i, &hh) in ising.h.iter().enumerate() {
                    if hh != 0.0 {
                        c.push(atlas_quantum::Gate::Rz {
                            q: i,
                            theta: 2.0 * g * hh,
                        })
                        .expect("v");
                    }
                }
                for (&(i, j), &jij) in &ising.j {
                    if jij != 0.0 {
                        c.push(atlas_quantum::Gate::Cx {
                            control: i,
                            target: j,
                        })
                        .expect("v");
                        c.push(atlas_quantum::Gate::Rz {
                            q: j,
                            theta: 2.0 * g * jij,
                        })
                        .expect("v");
                        c.push(atlas_quantum::Gate::Cx {
                            control: i,
                            target: j,
                        })
                        .expect("v");
                    }
                }
                let b = betas[layer];
                for q in 0..ising.n {
                    c.push(atlas_quantum::Gate::Rx { q, theta: 2.0 * b })
                        .expect("v");
                }
            }
            c
        };
        let sv = self.backend.execute(&circuit)?;
        let value = ham.expectation(&sv);
        let grad = qaoa.parameter_gradient(ising, &ham, &self.backend, &params)?;
        Ok((value, grad))
    }
}

/// Configuration for the subprocess (Python-bridge) executor.
#[derive(Debug, Clone)]
pub struct BridgeConfig {
    /// Python interpreter path (the venv's python).
    pub python_exe: PathBuf,
    /// Directory containing the `atlas_bridge` package (the `python/` dir).
    pub bridge_dir: PathBuf,
    /// Per-call timeout (cancellation).
    pub timeout: Duration,
}

/// Executes circuits through a framework via the Python bridge subprocess.
#[derive(Debug, Clone)]
pub struct SubprocessExecutor {
    backend_id: String,
    framework: String,
    supports_gradient: bool,
    config: BridgeConfig,
}

impl SubprocessExecutor {
    /// Creates a subprocess executor for `backend_id`.
    #[must_use]
    pub fn new(backend_id: &str, config: BridgeConfig) -> Self {
        let framework = backend_id
            .split('.')
            .next()
            .unwrap_or("unknown")
            .to_string();
        let supports_gradient = backend_id.starts_with("pennylane.");
        Self {
            backend_id: backend_id.to_string(),
            framework,
            supports_gradient,
            config,
        }
    }

    /// Sends a request to the worker and parses the response.
    ///
    /// Enforces the configured timeout by killing the child if it overruns
    /// (execution cancellation).
    ///
    /// # Errors
    /// [`AtlasError::Io`] on process/IO failure; [`AtlasError::Serialization`]
    /// on protocol parse failure.
    pub fn call(&self, request: &ExecutionRequest) -> Result<ExecutionResponse> {
        let body =
            serde_json::to_string(request).map_err(|e| AtlasError::Serialization(e.to_string()))?;

        let mut child = Command::new(&self.config.python_exe)
            .args(["-m", "atlas_bridge.worker"])
            .current_dir(&self.config.bridge_dir)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| AtlasError::Io(format!("spawn python worker: {e}")))?;

        // Feed the request and close stdin.
        {
            let mut stdin = child
                .stdin
                .take()
                .ok_or_else(|| AtlasError::Io("failed to open worker stdin".into()))?;
            stdin
                .write_all(body.as_bytes())
                .map_err(|e| AtlasError::Io(format!("write worker stdin: {e}")))?;
        }

        // Read stdout/stderr on separate threads so a timeout can intervene.
        let mut stdout = child.stdout.take().unwrap();
        let mut stderr = child.stderr.take().unwrap();
        let (otx, orx) = mpsc::channel();
        let (etx, erx) = mpsc::channel();
        thread::spawn(move || {
            let mut s = String::new();
            let _ = stdout.read_to_string(&mut s);
            let _ = otx.send(s);
        });
        thread::spawn(move || {
            let mut s = String::new();
            let _ = stderr.read_to_string(&mut s);
            let _ = etx.send(s);
        });

        // Poll for completion with a timeout.
        let start = Instant::now();
        loop {
            match child.try_wait() {
                Ok(Some(_status)) => break,
                Ok(None) => {
                    if start.elapsed() > self.config.timeout {
                        let _ = child.kill();
                        return Err(AtlasError::Io(format!(
                            "worker timed out after {:?} (cancelled)",
                            self.config.timeout
                        )));
                    }
                    thread::sleep(Duration::from_millis(10));
                }
                Err(e) => return Err(AtlasError::Io(format!("wait worker: {e}"))),
            }
        }

        let out = orx.recv_timeout(Duration::from_secs(5)).unwrap_or_default();
        let err = erx.recv_timeout(Duration::from_secs(1)).unwrap_or_default();

        let trimmed = out.trim();
        if trimmed.is_empty() {
            return Err(AtlasError::Io(format!(
                "worker produced no output. stderr: {}",
                err.trim()
            )));
        }
        // The worker prints exactly one JSON object; take the last non-empty line.
        let line = trimmed
            .lines()
            .rev()
            .find(|l| !l.trim().is_empty())
            .unwrap_or(trimmed);
        serde_json::from_str(line).map_err(|e| {
            AtlasError::Serialization(format!("parse worker response: {e}; raw: {line}"))
        })
    }
}

/// Public wrapper around the response→outcome conversion (used by the
/// persistent worker).
///
/// # Errors
/// [`AtlasError::InvalidArgument`] if the backend reported an error;
/// [`AtlasError::Serialization`] if the response is missing provenance.
pub fn outcome_from_response_pub(resp: ExecutionResponse) -> Result<ExecutionOutcome> {
    outcome_from_response(resp)
}

fn outcome_from_response(resp: ExecutionResponse) -> Result<ExecutionOutcome> {
    if !resp.ok {
        let err = resp
            .error
            .map(|e| format!("{}: {}", e.code, e.message))
            .unwrap_or_default();
        return Err(AtlasError::InvalidArgument(format!("backend error: {err}")));
    }
    let statevector = resp.statevector.map(|sp| {
        sp.real
            .iter()
            .zip(sp.imag.iter())
            .map(|(&r, &i)| Complex64::new(r, i))
            .collect::<Vec<_>>()
    });
    let provenance = resp
        .provenance
        .ok_or_else(|| AtlasError::Serialization("response missing provenance".into()))?;
    Ok(ExecutionOutcome {
        backend_id: resp.backend_id,
        framework: resp.framework.unwrap_or_default(),
        provenance,
        statevector,
        probabilities: resp.probabilities,
        expectation: resp.expectation,
        gradient: resp.gradient,
    })
}

impl QuantumExecutor for SubprocessExecutor {
    fn backend_id(&self) -> &str {
        &self.backend_id
    }

    fn framework(&self) -> &str {
        &self.framework
    }

    fn supports_gradient(&self) -> bool {
        self.supports_gradient
    }

    fn run(&self, circuit: &Circuit, hamiltonian: Option<&Ising>) -> Result<ExecutionOutcome> {
        let req = ExecutionRequest::statevector(&self.backend_id, circuit.clone(), hamiltonian);
        let resp = self.call(&req)?;
        outcome_from_response(resp)
    }

    fn qaoa_gradient(
        &self,
        ising: &Ising,
        gammas: &[f64],
        betas: &[f64],
        diff_method: &str,
    ) -> Result<(f64, Vec<f64>)> {
        if !self.supports_gradient {
            return Err(AtlasError::InvalidArgument(format!(
                "backend {} does not support gradients",
                self.backend_id
            )));
        }
        let req = ExecutionRequest::qaoa_gradient(
            &self.backend_id,
            ising,
            gammas.to_vec(),
            betas.to_vec(),
            diff_method,
        );
        let resp = self.call(&req)?;
        let outcome = outcome_from_response(resp)?;
        let value = outcome.expectation.ok_or_else(|| {
            AtlasError::Serialization("gradient response missing expectation".into())
        })?;
        let grad = outcome.gradient.ok_or_else(|| {
            AtlasError::Serialization("gradient response missing gradient".into())
        })?;
        Ok((value, grad))
    }
}

/// A convenience wrapper so native and subprocess executors can live in one
/// collection.
pub enum AnyExecutor {
    /// The Rust-native executor.
    Native(NativeExecutor),
    /// A subprocess framework executor.
    Subprocess(SubprocessExecutor),
}

impl QuantumExecutor for AnyExecutor {
    fn backend_id(&self) -> &str {
        match self {
            AnyExecutor::Native(e) => e.backend_id(),
            AnyExecutor::Subprocess(e) => e.backend_id(),
        }
    }
    fn framework(&self) -> &str {
        match self {
            AnyExecutor::Native(e) => e.framework(),
            AnyExecutor::Subprocess(e) => e.framework(),
        }
    }
    fn supports_gradient(&self) -> bool {
        match self {
            AnyExecutor::Native(e) => e.supports_gradient(),
            AnyExecutor::Subprocess(e) => e.supports_gradient(),
        }
    }
    fn run(&self, circuit: &Circuit, hamiltonian: Option<&Ising>) -> Result<ExecutionOutcome> {
        match self {
            AnyExecutor::Native(e) => e.run(circuit, hamiltonian),
            AnyExecutor::Subprocess(e) => e.run(circuit, hamiltonian),
        }
    }
    fn qaoa_gradient(
        &self,
        ising: &Ising,
        gammas: &[f64],
        betas: &[f64],
        diff_method: &str,
    ) -> Result<(f64, Vec<f64>)> {
        match self {
            AnyExecutor::Native(e) => e.qaoa_gradient(ising, gammas, betas, diff_method),
            AnyExecutor::Subprocess(e) => e.qaoa_gradient(ising, gammas, betas, diff_method),
        }
    }
}

/// Fetches capability information from the bridge (which frameworks/devices are
/// operational). Returns the raw JSON value for flexibility.
///
/// # Errors
/// [`AtlasError::Io`]/[`AtlasError::Serialization`] on failure.
pub fn probe_capabilities(config: &BridgeConfig) -> Result<serde_json::Value> {
    let exec = SubprocessExecutor::new("capabilities", config.clone());
    let req = ExecutionRequest::capabilities();
    let _ = RequestKind::Capabilities; // keep variant referenced
    let resp_line = exec.call_raw(&req)?;
    serde_json::from_str(&resp_line).map_err(|e| AtlasError::Serialization(e.to_string()))
}

impl SubprocessExecutor {
    /// Like [`SubprocessExecutor::call`] but returns the raw JSON line.
    fn call_raw(&self, request: &ExecutionRequest) -> Result<String> {
        let body =
            serde_json::to_string(request).map_err(|e| AtlasError::Serialization(e.to_string()))?;
        let mut child = Command::new(&self.config.python_exe)
            .args(["-m", "atlas_bridge.worker"])
            .current_dir(&self.config.bridge_dir)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| AtlasError::Io(format!("spawn python worker: {e}")))?;
        {
            let mut stdin = child.stdin.take().unwrap();
            stdin
                .write_all(body.as_bytes())
                .map_err(|e| AtlasError::Io(e.to_string()))?;
        }
        let output = child
            .wait_with_output()
            .map_err(|e| AtlasError::Io(e.to_string()))?;
        let out = String::from_utf8_lossy(&output.stdout);
        let line = out
            .trim()
            .lines()
            .rev()
            .find(|l| !l.trim().is_empty())
            .unwrap_or("")
            .to_string();
        if line.is_empty() {
            return Err(AtlasError::Io(format!(
                "no output; stderr: {}",
                String::from_utf8_lossy(&output.stderr).trim()
            )));
        }
        Ok(line)
    }
}
