//! §7.3 — Persistent concurrent worker infrastructure.
//!
//! A pool of long-lived workers, each on its own thread, fed by a **bounded**
//! job queue (backpressure when full). Jobs are dispatched to whichever worker
//! is free; each worker owns one persistent process so framework imports are
//! amortized. Unhealthy workers are detected and **restarted** via a factory.
//!
//! The pool is generic over [`PoolWorker`] so its concurrency/backpressure/
//! restart logic is tested hermetically with a mock, and used with the real
//! [`crate::persistent::PersistentWorker`] in live tests.

use std::sync::mpsc::{sync_channel, Receiver, SyncSender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use atlas_core::{AtlasError, Result};

use crate::protocol::{ExecutionRequest, ExecutionResponse};

/// A worker that can serve requests on a dedicated thread.
pub trait PoolWorker: Send {
    /// Serves one request.
    fn run_request(&mut self, request: &ExecutionRequest) -> Result<ExecutionResponse>;
    /// Whether the worker is healthy.
    fn is_healthy(&self) -> bool;
}

impl PoolWorker for crate::persistent::PersistentWorker {
    fn run_request(&mut self, request: &ExecutionRequest) -> Result<ExecutionResponse> {
        self.call(request)
    }
    fn is_healthy(&self) -> bool {
        PersistentWorker::is_healthy(self)
    }
}

use crate::persistent::PersistentWorker;

type Job = (ExecutionRequest, SyncSender<Result<ExecutionResponse>>);

/// A bounded concurrent pool of persistent workers.
pub struct WorkerPool {
    submit: Option<SyncSender<Job>>,
    handles: Vec<JoinHandle<()>>,
}

impl WorkerPool {
    /// Creates a pool of `size` workers built by `factory`, with a bounded job
    /// queue of `queue_capacity` (backpressure once full).
    ///
    /// `factory` is called to build each worker and to **restart** a worker that
    /// becomes unhealthy.
    ///
    /// # Errors
    /// [`AtlasError::InvalidArgument`] if `size == 0`.
    pub fn new<W, F>(size: usize, queue_capacity: usize, factory: F) -> Result<Self>
    where
        W: PoolWorker + 'static,
        F: Fn() -> Result<W> + Send + Sync + 'static,
    {
        if size == 0 {
            return Err(AtlasError::InvalidArgument("pool size must be >= 1".into()));
        }
        let (submit, rx) = sync_channel::<Job>(queue_capacity);
        let shared = Arc::new(Mutex::new(rx));
        let factory = Arc::new(factory);
        let mut handles = Vec::with_capacity(size);
        for _ in 0..size {
            let rx: Arc<Mutex<Receiver<Job>>> = Arc::clone(&shared);
            let factory = Arc::clone(&factory);
            handles.push(std::thread::spawn(move || {
                let mut worker = factory().ok();
                loop {
                    // Lock only to receive a job, then release so peers proceed.
                    let job = {
                        let guard = rx.lock().expect("pool rx lock");
                        guard.recv()
                    };
                    let Ok((request, reply)) = job else { break };
                    // Lazily (re)build an unhealthy/missing worker.
                    if worker.as_ref().map(|w| !w.is_healthy()).unwrap_or(true) {
                        worker = factory().ok();
                    }
                    let result = match worker.as_mut() {
                        Some(w) => w.run_request(&request),
                        None => Err(AtlasError::Io("worker unavailable (restart failed)".into())),
                    };
                    let _ = reply.send(result);
                }
            }));
        }
        Ok(Self {
            submit: Some(submit),
            handles,
        })
    }

    /// Submits a request, blocking if the queue is full (backpressure), and
    /// returns the worker's response.
    ///
    /// # Errors
    /// [`AtlasError::Io`] if the pool is shut down or a worker failed.
    pub fn submit(&self, request: ExecutionRequest) -> Result<ExecutionResponse> {
        let (tx, rx) = sync_channel(1);
        self.submit
            .as_ref()
            .ok_or_else(|| AtlasError::Io("pool is shut down".into()))?
            .send((request, tx))
            .map_err(|_| AtlasError::Io("pool submit failed (workers gone)".into()))?;
        rx.recv()
            .map_err(|_| AtlasError::Io("pool worker dropped the job".into()))?
    }

    /// Shuts the pool down, joining all worker threads.
    pub fn shutdown(mut self) {
        self.submit.take(); // drop sender → workers' recv returns Err → exit
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

impl Drop for WorkerPool {
    fn drop(&mut self) {
        self.submit.take();
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{ExecutionResponse, Provenance};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    /// A mock worker that echoes the backend id and counts builds.
    struct MockWorker {
        healthy: bool,
    }
    impl PoolWorker for MockWorker {
        fn run_request(&mut self, request: &ExecutionRequest) -> Result<ExecutionResponse> {
            // Simulate a little work so concurrency is observable.
            std::thread::sleep(Duration::from_millis(5));
            Ok(ExecutionResponse {
                ok: true,
                backend_id: request.backend_id.clone(),
                framework: Some("mock".into()),
                framework_version: None,
                provenance: Some(Provenance {
                    simulated: true,
                    physical: false,
                    representation: "mock".into(),
                    precision: "f64".into(),
                    exact: true,
                    device: "mock".into(),
                    diff_method: None,
                }),
                statevector: None,
                probabilities: None,
                expectation: Some(0.0),
                gradient: None,
                error: None,
            })
        }
        fn is_healthy(&self) -> bool {
            self.healthy
        }
    }

    fn req(id: &str) -> ExecutionRequest {
        ExecutionRequest::capabilities().tap(id)
    }

    // Small helper to set a backend id on a capabilities request.
    trait Tap {
        fn tap(self, id: &str) -> Self;
    }
    impl Tap for ExecutionRequest {
        fn tap(mut self, id: &str) -> Self {
            self.backend_id = id.to_string();
            self
        }
    }

    #[test]
    fn pool_serves_concurrent_requests() {
        let pool = WorkerPool::new(4, 8, || Ok(MockWorker { healthy: true })).unwrap();
        let pool = Arc::new(pool);
        let mut handles = Vec::new();
        for i in 0..16 {
            let p = Arc::clone(&pool);
            handles.push(std::thread::spawn(move || {
                let r = p.submit(req(&format!("backend-{i}"))).unwrap();
                assert!(r.ok);
                r.backend_id
            }));
        }
        let ids: Vec<String> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        assert_eq!(ids.len(), 16);
    }

    #[test]
    fn pool_restarts_unhealthy_workers() {
        static BUILDS: AtomicUsize = AtomicUsize::new(0);
        BUILDS.store(0, Ordering::SeqCst);
        // First build is unhealthy; subsequent builds are healthy → pool rebuilds.
        let pool = WorkerPool::new(1, 2, || {
            let n = BUILDS.fetch_add(1, Ordering::SeqCst);
            Ok(MockWorker { healthy: n > 0 })
        })
        .unwrap();
        // The first submit sees an unhealthy worker, rebuilds a healthy one.
        let r = pool.submit(req("x")).unwrap();
        assert!(r.ok);
        assert!(
            BUILDS.load(Ordering::SeqCst) >= 2,
            "worker should have been restarted"
        );
    }

    #[test]
    fn zero_size_pool_is_rejected() {
        let res = WorkerPool::new(0, 1, || Ok(MockWorker { healthy: true }));
        assert!(res.is_err());
    }
}
