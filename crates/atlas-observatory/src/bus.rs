//! Bounded asynchronous telemetry bus.
//!
//! Events flow through a bounded Tokio `mpsc` channel. A full channel applies
//! **backpressure**: [`TelemetrySender::emit`] awaits until capacity frees up,
//! and [`TelemetrySender::try_emit`] fails fast. A [`CancelToken`] provides
//! cooperative **cancellation** so consumers can stop draining deterministically.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

use tokio::sync::{mpsc, Notify};

use crate::event::{EventPayload, ObservatoryEvent, SCHEMA_VERSION};

/// Clock mode controlling the `wall_clock_ns` field.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClockMode {
    /// Stamp events with the system wall clock.
    Wall,
    /// Leave `wall_clock_ns` as `None` (deterministic / replay-friendly).
    Deterministic,
}

/// A cooperative cancellation token (clonable; all clones share one state).
#[derive(Clone, Default)]
pub struct CancelToken {
    inner: Arc<CancelInner>,
}

#[derive(Default)]
struct CancelInner {
    cancelled: AtomicBool,
    notify: Notify,
}

impl CancelToken {
    /// Creates a fresh, un-cancelled token.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Requests cancellation and wakes any waiters.
    pub fn cancel(&self) {
        self.inner.cancelled.store(true, Ordering::SeqCst);
        self.inner.notify.notify_waiters();
    }

    /// Whether cancellation has been requested.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.inner.cancelled.load(Ordering::SeqCst)
    }

    /// Resolves once cancellation is requested (immediately if already set).
    pub async fn cancelled(&self) {
        loop {
            if self.is_cancelled() {
                return;
            }
            let fut = self.inner.notify.notified();
            if self.is_cancelled() {
                return;
            }
            fut.await;
            if self.is_cancelled() {
                return;
            }
        }
    }
}

/// Error returned when a non-blocking emit cannot proceed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TrySendError {
    /// The channel is at capacity (backpressure).
    Full,
    /// The receiver has been dropped.
    Closed,
}

/// The producer half of the telemetry bus.
#[derive(Clone)]
pub struct TelemetrySender {
    tx: mpsc::Sender<ObservatoryEvent>,
    seq: Arc<AtomicU64>,
    clock: ClockMode,
}

impl TelemetrySender {
    fn next_event(&self, payload: EventPayload) -> ObservatoryEvent {
        let sequence = self.seq.fetch_add(1, Ordering::SeqCst);
        let wall_clock_ns = match self.clock {
            ClockMode::Deterministic => None,
            ClockMode::Wall => std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .ok()
                .map(|d| d.as_nanos() as u64),
        };
        ObservatoryEvent {
            schema_version: SCHEMA_VERSION,
            sequence,
            wall_clock_ns,
            payload,
        }
    }

    /// Emits an event, awaiting on backpressure if the channel is full.
    ///
    /// Returns the emitted envelope on success, or `None` if the receiver was
    /// dropped.
    pub async fn emit(&self, payload: EventPayload) -> Option<ObservatoryEvent> {
        let ev = self.next_event(payload);
        match self.tx.send(ev.clone()).await {
            Ok(()) => Some(ev),
            Err(_) => None,
        }
    }

    /// Emits from a **synchronous** (non-async) thread, blocking on backpressure
    /// until the bounded channel has capacity. Must not be called from within a
    /// Tokio runtime thread. Returns `None` if the receiver was dropped.
    ///
    /// This is the bridge that lets the synchronous workload orchestrator drive
    /// the asynchronous bounded telemetry bus with genuine backpressure.
    pub fn blocking_emit(&self, payload: EventPayload) -> Option<ObservatoryEvent> {
        let ev = self.next_event(payload);
        match self.tx.blocking_send(ev.clone()) {
            Ok(()) => Some(ev),
            Err(_) => None,
        }
    }

    /// Emits without blocking. Returns [`TrySendError::Full`] under backpressure.
    ///
    /// # Errors
    /// [`TrySendError::Full`] if at capacity; [`TrySendError::Closed`] if the
    /// receiver was dropped.
    pub fn try_emit(&self, payload: EventPayload) -> Result<ObservatoryEvent, TrySendError> {
        let ev = self.next_event(payload);
        match self.tx.try_send(ev.clone()) {
            Ok(()) => Ok(ev),
            Err(mpsc::error::TrySendError::Full(_)) => Err(TrySendError::Full),
            Err(mpsc::error::TrySendError::Closed(_)) => Err(TrySendError::Closed),
        }
    }

    /// The next sequence number that would be assigned (for diagnostics).
    #[must_use]
    pub fn peek_sequence(&self) -> u64 {
        self.seq.load(Ordering::SeqCst)
    }
}

/// The consumer half of the telemetry bus.
pub struct TelemetryReceiver {
    rx: mpsc::Receiver<ObservatoryEvent>,
}

impl TelemetryReceiver {
    /// Receives the next event, or `None` once all senders are dropped.
    pub async fn recv(&mut self) -> Option<ObservatoryEvent> {
        self.rx.recv().await
    }

    /// Drains all events until the senders are dropped or `cancel` fires.
    /// On cancellation, any already-queued events are drained before returning.
    pub async fn collect_until(mut self, cancel: CancelToken) -> Vec<ObservatoryEvent> {
        let mut out = Vec::new();
        loop {
            tokio::select! {
                maybe = self.rx.recv() => match maybe {
                    Some(ev) => out.push(ev),
                    None => break,
                },
                () = cancel.cancelled() => {
                    while let Ok(ev) = self.rx.try_recv() {
                        out.push(ev);
                    }
                    break;
                }
            }
        }
        out
    }
}

/// Factory for the telemetry bus.
pub struct TelemetryBus;

impl TelemetryBus {
    /// Creates a bounded telemetry channel with the given `capacity` and clock.
    #[must_use]
    pub fn channel(capacity: usize, clock: ClockMode) -> (TelemetrySender, TelemetryReceiver) {
        let (tx, rx) = mpsc::channel(capacity.max(1));
        let sender = TelemetrySender {
            tx,
            seq: Arc::new(AtomicU64::new(0)),
            clock,
        };
        (sender, TelemetryReceiver { rx })
    }
}
