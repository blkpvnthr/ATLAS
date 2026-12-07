//! # atlas-observatory
//!
//! The Quantum Observatory backend (M3 / Phase 4 contracts):
//! - [`event`]: versioned, serde-serializable runtime event contracts.
//! - [`bus`]: a bounded asynchronous telemetry bus with backpressure and
//!   cooperative cancellation.
//!
//! These are the backend surface a future GLACIAL frontend consumes. No
//! frontend is built here; an isolated visualization harness validates the
//! contracts (see `atlas-cli`).

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod bus;
pub mod event;

pub use bus::{
    CancelToken, ClockMode, TelemetryBus, TelemetryReceiver, TelemetrySender, TrySendError,
};
pub use event::{EventPayload, ExecutionProvenance, ObservatoryEvent, SCHEMA_VERSION};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn event_serde_round_trip_and_replay_eq() {
        let ev = ObservatoryEvent {
            schema_version: SCHEMA_VERSION,
            sequence: 7,
            wall_clock_ns: Some(123),
            payload: EventPayload::HamiltonianExpectation { value: -2.5 },
        };
        let s = serde_json::to_string(&ev).unwrap();
        let back: ObservatoryEvent = serde_json::from_str(&s).unwrap();
        assert_eq!(ev, back);

        // replay_eq ignores wall clock.
        let mut other = ev.clone();
        other.wall_clock_ns = None;
        assert!(ev.replay_eq(&other));
        assert_ne!(ev, other);
    }

    #[tokio::test]
    async fn bus_assigns_monotonic_sequences_in_deterministic_mode() {
        let (tx, mut rx) = TelemetryBus::channel(8, ClockMode::Deterministic);
        for i in 0..5 {
            tx.emit(EventPayload::OptimizationConvergence {
                iteration: i,
                best_value: i as f64,
            })
            .await
            .unwrap();
        }
        drop(tx);
        let mut seqs = Vec::new();
        while let Some(ev) = rx.recv().await {
            assert_eq!(
                ev.wall_clock_ns, None,
                "deterministic mode has no wall clock"
            );
            seqs.push(ev.sequence);
        }
        assert_eq!(seqs, vec![0, 1, 2, 3, 4]);
    }

    #[tokio::test]
    async fn bounded_channel_applies_backpressure() {
        let (tx, mut rx) = TelemetryBus::channel(2, ClockMode::Deterministic);
        // Fill to capacity.
        tx.try_emit(EventPayload::ReplayMarker { note: "a".into() })
            .unwrap();
        tx.try_emit(EventPayload::ReplayMarker { note: "b".into() })
            .unwrap();
        // Third must fail with Full (backpressure).
        assert_eq!(
            tx.try_emit(EventPayload::ReplayMarker { note: "c".into() }),
            Err(TrySendError::Full)
        );
        // Make room, then it succeeds.
        let _ = rx.recv().await.unwrap();
        tx.try_emit(EventPayload::ReplayMarker { note: "c".into() })
            .unwrap();
    }

    #[tokio::test]
    async fn cancellation_stops_the_consumer() {
        let (tx, rx) = TelemetryBus::channel(16, ClockMode::Deterministic);
        let cancel = CancelToken::new();

        // Enqueue a few events then cancel.
        for i in 0..3 {
            tx.emit(EventPayload::ParameterUpdate {
                iteration: i,
                params: vec![i as f64],
            })
            .await
            .unwrap();
        }
        let cancel2 = cancel.clone();
        let consumer = tokio::spawn(async move { rx.collect_until(cancel2).await });

        // Give the consumer a moment, then cancel.
        tokio::task::yield_now().await;
        cancel.cancel();
        let collected = consumer.await.unwrap();
        // All already-queued events are drained before stopping.
        assert_eq!(collected.len(), 3);
        assert!(cancel.is_cancelled());
    }
}
