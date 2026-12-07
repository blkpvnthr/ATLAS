//! # atlas-experiment
//!
//! Scientific experiment persistence and deterministic replay (M3).
//!
//! An experiment is a metadata header plus the ordered sequence of
//! [`ObservatoryEvent`]s it emitted. Events are persisted as **JSONL** (one
//! event per line) for streaming, and the whole record as a single JSON
//! document for the reproducibility package.
//!
//! **Deterministic replay:** two runs of the same experiment with the same
//! seed produce event sequences that are equal under
//! [`ObservatoryEvent::replay_eq`] (i.e. identical except wall-clock stamps).
//! [`replay_equivalent`] verifies this.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

use atlas_core::{AtlasError, Result};
use atlas_observatory::ObservatoryEvent;
use serde::{Deserialize, Serialize};

/// Metadata header for an experiment record.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExperimentMetadata {
    /// Stable experiment identifier.
    pub experiment_id: String,
    /// Human-readable description.
    pub description: String,
    /// RNG / solver seed governing determinism (if any).
    pub seed: u64,
    /// Engine version string.
    pub engine_version: String,
    /// Optional creation wall-clock (ns since epoch); excluded from replay eq.
    pub created_wall_clock_ns: Option<u64>,
}

/// A complete experiment record: metadata + ordered events.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExperimentRecord {
    /// Header.
    pub metadata: ExperimentMetadata,
    /// Events in emission order.
    pub events: Vec<ObservatoryEvent>,
}

impl ExperimentRecord {
    /// Creates a record, sorting events by sequence number for a canonical order.
    #[must_use]
    pub fn new(metadata: ExperimentMetadata, mut events: Vec<ObservatoryEvent>) -> Self {
        events.sort_by_key(|e| e.sequence);
        Self { metadata, events }
    }

    /// Serializes the whole record to a pretty JSON document.
    ///
    /// # Errors
    /// [`AtlasError::Serialization`] on failure.
    pub fn to_json(&self) -> Result<String> {
        serde_json::to_string_pretty(self).map_err(|e| AtlasError::Serialization(e.to_string()))
    }

    /// Writes the record as a single JSON document.
    ///
    /// # Errors
    /// [`AtlasError::Io`]/[`AtlasError::Serialization`] on failure.
    pub fn save_json(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| AtlasError::Io(e.to_string()))?;
        }
        let json = self.to_json()?;
        fs::write(path, json).map_err(|e| AtlasError::Io(e.to_string()))
    }

    /// Loads a record from a single JSON document.
    ///
    /// # Errors
    /// [`AtlasError::Io`]/[`AtlasError::Serialization`] on failure.
    pub fn load_json(path: &Path) -> Result<Self> {
        let data = fs::read_to_string(path).map_err(|e| AtlasError::Io(e.to_string()))?;
        serde_json::from_str(&data).map_err(|e| AtlasError::Serialization(e.to_string()))
    }
}

/// Writes events to a JSONL file (one compact JSON object per line).
///
/// # Errors
/// [`AtlasError::Io`]/[`AtlasError::Serialization`] on failure.
pub fn write_jsonl(path: &Path, events: &[ObservatoryEvent]) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| AtlasError::Io(e.to_string()))?;
    }
    let file = File::create(path).map_err(|e| AtlasError::Io(e.to_string()))?;
    let mut w = BufWriter::new(file);
    for ev in events {
        let line =
            serde_json::to_string(ev).map_err(|e| AtlasError::Serialization(e.to_string()))?;
        w.write_all(line.as_bytes())
            .map_err(|e| AtlasError::Io(e.to_string()))?;
        w.write_all(b"\n")
            .map_err(|e| AtlasError::Io(e.to_string()))?;
    }
    w.flush().map_err(|e| AtlasError::Io(e.to_string()))
}

/// Reads events from a JSONL file.
///
/// # Errors
/// [`AtlasError::Io`]/[`AtlasError::Serialization`] on failure.
pub fn read_jsonl(path: &Path) -> Result<Vec<ObservatoryEvent>> {
    let file = File::open(path).map_err(|e| AtlasError::Io(e.to_string()))?;
    let reader = BufReader::new(file);
    let mut out = Vec::new();
    for line in reader.lines() {
        let line = line.map_err(|e| AtlasError::Io(e.to_string()))?;
        if line.trim().is_empty() {
            continue;
        }
        let ev: ObservatoryEvent =
            serde_json::from_str(&line).map_err(|e| AtlasError::Serialization(e.to_string()))?;
        out.push(ev);
    }
    Ok(out)
}

/// Returns true if two event sequences are replay-equivalent: same length and
/// pairwise [`ObservatoryEvent::replay_eq`] in sequence order.
#[must_use]
pub fn replay_equivalent(a: &[ObservatoryEvent], b: &[ObservatoryEvent]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    a.iter().zip(b.iter()).all(|(x, y)| x.replay_eq(y))
}

/// A deterministic replayer: iterates events in sequence order, invoking a
/// visitor. The visitor sees exactly the recorded evolution, enabling faithful
/// reconstruction (e.g. re-feeding the Q-sphere).
pub struct Replayer {
    events: Vec<ObservatoryEvent>,
}

impl Replayer {
    /// Builds a replayer, canonicalizing event order by sequence number.
    #[must_use]
    pub fn new(mut events: Vec<ObservatoryEvent>) -> Self {
        events.sort_by_key(|e| e.sequence);
        Self { events }
    }

    /// Number of events.
    #[must_use]
    pub fn len(&self) -> usize {
        self.events.len()
    }

    /// Whether there are no events.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.events.is_empty()
    }

    /// Replays all events in order, invoking `visit` on each.
    pub fn replay<F: FnMut(&ObservatoryEvent)>(&self, mut visit: F) {
        for ev in &self.events {
            visit(ev);
        }
    }

    /// Consumes the replayer and returns the canonical event vector.
    #[must_use]
    pub fn into_events(self) -> Vec<ObservatoryEvent> {
        self.events
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use atlas_observatory::{EventPayload, ObservatoryEvent, SCHEMA_VERSION};

    fn sample_events(with_clock: bool) -> Vec<ObservatoryEvent> {
        (0..5)
            .map(|i| ObservatoryEvent {
                schema_version: SCHEMA_VERSION,
                sequence: i,
                wall_clock_ns: if with_clock { Some(1000 + i) } else { None },
                payload: EventPayload::OptimizationConvergence {
                    iteration: i as usize,
                    best_value: -(i as f64),
                },
            })
            .collect()
    }

    #[test]
    fn jsonl_round_trip() {
        let dir = std::env::temp_dir().join("atlas_exp_test");
        let path = dir.join("events.jsonl");
        let events = sample_events(false);
        write_jsonl(&path, &events).unwrap();
        let back = read_jsonl(&path).unwrap();
        assert_eq!(events, back);
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn replay_equivalence_ignores_wall_clock() {
        let a = sample_events(true);
        let b = sample_events(false); // same payloads/sequences, no clock
        assert!(replay_equivalent(&a, &b));
    }

    #[test]
    fn replay_visits_in_sequence_order() {
        // Shuffle sequence order; replayer must canonicalize.
        let mut events = sample_events(false);
        events.reverse();
        let replayer = Replayer::new(events);
        let mut seen = Vec::new();
        replayer.replay(|e| seen.push(e.sequence));
        assert_eq!(seen, vec![0, 1, 2, 3, 4]);
    }

    #[test]
    fn record_json_round_trip() {
        let meta = ExperimentMetadata {
            experiment_id: "exp-1".into(),
            description: "test".into(),
            seed: 42,
            engine_version: "0.1.0".into(),
            created_wall_clock_ns: None,
        };
        let rec = ExperimentRecord::new(meta, sample_events(false));
        let json = rec.to_json().unwrap();
        let back: ExperimentRecord = serde_json::from_str(&json).unwrap();
        assert_eq!(rec, back);
    }
}
