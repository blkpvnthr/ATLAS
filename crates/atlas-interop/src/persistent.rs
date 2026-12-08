//! M5.1.1 — Persistent multi-framework execution worker.
//!
//! A single long-lived `python -m atlas_bridge.worker --serve` process serves
//! many requests over newline-delimited JSON, so Qiskit/Cirq/PennyLane are
//! imported **once** (not per gate/op). The Rust runtime retains orchestration.
//! A background reader thread enables per-request timeouts; failures are detected
//! and the worker can be restarted.

use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::thread;

use atlas_core::{AtlasError, Complex64, Result};
use atlas_opt::Ising;
use atlas_quantum::Circuit;

use crate::executor::{BridgeConfig, ExecutionOutcome};
use crate::protocol::{ExecutionRequest, ExecutionResponse};

/// A persistent worker process.
pub struct PersistentWorker {
    child: Child,
    stdin: ChildStdin,
    rx: Receiver<String>,
    config: BridgeConfig,
    healthy: bool,
}

impl PersistentWorker {
    /// Spawns a persistent worker and waits for its readiness line.
    ///
    /// # Errors
    /// [`AtlasError::Io`] on spawn/handshake failure.
    pub fn spawn(config: BridgeConfig) -> Result<Self> {
        let mut child = Command::new(&config.python_exe)
            .args(["-m", "atlas_bridge.worker", "--serve"])
            .current_dir(&config.bridge_dir)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| AtlasError::Io(format!("spawn persistent worker: {e}")))?;

        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| AtlasError::Io("no stdin".into()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| AtlasError::Io("no stdout".into()))?;
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let reader = BufReader::new(stdout);
            for line in reader.lines() {
                match line {
                    Ok(l) => {
                        if tx.send(l).is_err() {
                            break;
                        }
                    }
                    Err(_) => break,
                }
            }
        });

        let mut worker = Self {
            child,
            stdin,
            rx,
            config,
            healthy: true,
        };
        // Handshake: the serve loop emits a readiness line first.
        let ready = worker.recv_line()?;
        if !ready.contains("\"ready\"") {
            worker.healthy = false;
            return Err(AtlasError::Io(format!(
                "unexpected worker handshake: {ready}"
            )));
        }
        Ok(worker)
    }

    fn recv_line(&mut self) -> Result<String> {
        match self.rx.recv_timeout(self.config.timeout) {
            Ok(l) => Ok(l),
            Err(mpsc::RecvTimeoutError::Timeout) => {
                self.healthy = false;
                let _ = self.child.kill();
                Err(AtlasError::Io(format!(
                    "worker timed out after {:?}",
                    self.config.timeout
                )))
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                self.healthy = false;
                Err(AtlasError::Io("worker stdout closed (process died)".into()))
            }
        }
    }

    /// Whether the worker is believed healthy.
    #[must_use]
    pub fn is_healthy(&self) -> bool {
        self.healthy
    }

    /// Sends a request and reads one response (keeping the worker warm).
    ///
    /// # Errors
    /// [`AtlasError::Io`]/[`AtlasError::Serialization`] on failure (marks the
    /// worker unhealthy so a caller can restart).
    pub fn call(&mut self, request: &ExecutionRequest) -> Result<ExecutionResponse> {
        if !self.healthy {
            return Err(AtlasError::Io(
                "worker is unhealthy; restart required".into(),
            ));
        }
        let body =
            serde_json::to_string(request).map_err(|e| AtlasError::Serialization(e.to_string()))?;
        self.stdin
            .write_all(body.as_bytes())
            .and_then(|_| self.stdin.write_all(b"\n"))
            .and_then(|_| self.stdin.flush())
            .map_err(|e| {
                self.healthy = false;
                AtlasError::Io(format!("write to worker: {e}"))
            })?;
        let line = self.recv_line()?;
        serde_json::from_str(&line)
            .map_err(|e| AtlasError::Serialization(format!("parse response: {e}; raw: {line}")))
    }

    /// Executes a circuit on `backend_id`, returning the canonical outcome.
    ///
    /// # Errors
    /// Propagates [`PersistentWorker::call`] errors and backend errors.
    pub fn run(
        &mut self,
        backend_id: &str,
        circuit: &Circuit,
        hamiltonian: Option<&Ising>,
    ) -> Result<ExecutionOutcome> {
        let req = ExecutionRequest::statevector(backend_id, circuit.clone(), hamiltonian);
        let resp = self.call(&req)?;
        crate::executor::outcome_from_response_pub(resp)
    }

    /// Gracefully shuts the worker down.
    pub fn shutdown(mut self) {
        let _ = self.stdin.write_all(b"{\"request\":\"shutdown\"}\n");
        let _ = self.stdin.flush();
        // Give it a moment, then ensure it is reaped.
        let _ = self.child.wait();
    }
}

impl Drop for PersistentWorker {
    fn drop(&mut self) {
        let _ = self.stdin.write_all(b"{\"request\":\"shutdown\"}\n");
        let _ = self.stdin.flush();
        let _ = self.child.kill();
    }
}

/// Converts a response statevector payload into complex amplitudes.
#[must_use]
pub fn amplitudes_from(resp: &ExecutionResponse) -> Option<Vec<Complex64>> {
    resp.statevector.as_ref().map(|sp| {
        sp.real
            .iter()
            .zip(sp.imag.iter())
            .map(|(&r, &i)| Complex64::new(r, i))
            .collect()
    })
}
