//! M5.7 — Persistent computational evidence memory (Bronze / Silver / Gold).
//!
//! Three logically separated evidence tiers, persisted as JSONL (reusing the
//! `atlas-experiment` persistence philosophy — no new storage dependency):
//! - **Bronze**: raw computational evidence (traces, measurements, failures).
//! - **Silver**: evaluated evidence (verification, cross-framework comparisons).
//! - **Gold**: qualified memory (validated profiles, calibrated models).
//!
//! Gold promotion requires **explicit acceptance criteria** and traceable
//! supporting evidence — successful execution is never auto-promoted to verified
//! knowledge. Interfaces are prepared for future independent STRIX verification.

use std::fs;
use std::path::{Path, PathBuf};

use atlas_core::{AtlasError, Result};
use serde::{Deserialize, Serialize};

/// Evidence tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Tier {
    /// Raw computational evidence.
    Bronze,
    /// Evaluated evidence.
    Silver,
    /// Qualified memory.
    Gold,
}

impl Tier {
    fn filename(self) -> &'static str {
        match self {
            Tier::Bronze => "bronze.jsonl",
            Tier::Silver => "silver.jsonl",
            Tier::Gold => "gold.jsonl",
        }
    }
}

/// A single evidence record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvidenceRecord {
    /// Stable id.
    pub id: String,
    /// Tier.
    pub tier: Tier,
    /// Kind (e.g. `"execution_trace"`, `"verification"`, `"strategy_profile"`).
    pub kind: String,
    /// Monotonic sequence (deterministic ordering).
    pub sequence: u64,
    /// Ids of the evidence that supports this record (traceability).
    pub supported_by: Vec<String>,
    /// Arbitrary JSON payload.
    pub payload: serde_json::Value,
}

/// Acceptance criteria for promoting evidence to a higher tier.
#[derive(Debug, Clone, Copy)]
pub struct PromotionCriteria {
    /// Minimum independent supporting records required.
    pub min_support: usize,
    /// Maximum tolerated numerical error (checked against `payload.error` if present).
    pub max_error: f64,
    /// Minimum reproducibility count (checked against `payload.reproduced` if present).
    pub min_reproductions: u64,
}

impl Default for PromotionCriteria {
    fn default() -> Self {
        Self {
            min_support: 1,
            max_error: 1e-6,
            min_reproductions: 3,
        }
    }
}

/// A file-backed evidence store with the three tiers.
#[derive(Debug, Clone)]
pub struct EvidenceStore {
    dir: PathBuf,
}

impl EvidenceStore {
    /// Opens (creating) an evidence store rooted at `dir`.
    ///
    /// # Errors
    /// [`AtlasError::Io`] if the directory cannot be created.
    pub fn open(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        fs::create_dir_all(&dir).map_err(|e| AtlasError::Io(e.to_string()))?;
        Ok(Self { dir })
    }

    fn append(&self, record: &EvidenceRecord) -> Result<()> {
        let path = self.dir.join(record.tier.filename());
        let line =
            serde_json::to_string(record).map_err(|e| AtlasError::Serialization(e.to_string()))?;
        let mut existing = fs::read_to_string(&path).unwrap_or_default();
        existing.push_str(&line);
        existing.push('\n');
        fs::write(&path, existing).map_err(|e| AtlasError::Io(e.to_string()))
    }

    /// Records raw Bronze evidence.
    ///
    /// # Errors
    /// Persistence errors.
    pub fn record_bronze(
        &self,
        id: &str,
        kind: &str,
        sequence: u64,
        payload: serde_json::Value,
    ) -> Result<EvidenceRecord> {
        let rec = EvidenceRecord {
            id: id.into(),
            tier: Tier::Bronze,
            kind: kind.into(),
            sequence,
            supported_by: vec![],
            payload,
        };
        self.append(&rec)?;
        Ok(rec)
    }

    /// Reads all records of a tier.
    ///
    /// # Errors
    /// Persistence errors.
    pub fn read(&self, tier: Tier) -> Result<Vec<EvidenceRecord>> {
        let path = self.dir.join(tier.filename());
        let data = match fs::read_to_string(&path) {
            Ok(d) => d,
            Err(_) => return Ok(vec![]),
        };
        let mut out = Vec::new();
        for line in data.lines().filter(|l| !l.trim().is_empty()) {
            out.push(
                serde_json::from_str(line).map_err(|e| AtlasError::Serialization(e.to_string()))?,
            );
        }
        Ok(out)
    }

    /// Promotes an evaluated record to Silver, recording its supporting evidence.
    ///
    /// # Errors
    /// Persistence errors.
    pub fn promote_silver(
        &self,
        id: &str,
        kind: &str,
        sequence: u64,
        supported_by: Vec<String>,
        payload: serde_json::Value,
    ) -> Result<EvidenceRecord> {
        let rec = EvidenceRecord {
            id: id.into(),
            tier: Tier::Silver,
            kind: kind.into(),
            sequence,
            supported_by,
            payload,
        };
        self.append(&rec)?;
        Ok(rec)
    }

    /// Attempts Gold promotion of a Silver record, enforcing `criteria`.
    /// Returns `Ok(None)` (not promoted) if criteria are unmet — never fabricates.
    ///
    /// # Errors
    /// Persistence errors.
    pub fn try_promote_gold(
        &self,
        silver: &EvidenceRecord,
        criteria: &PromotionCriteria,
        sequence: u64,
    ) -> Result<Option<EvidenceRecord>> {
        if silver.supported_by.len() < criteria.min_support {
            return Ok(None);
        }
        if let Some(err) = silver.payload.get("error").and_then(|v| v.as_f64()) {
            if err > criteria.max_error {
                return Ok(None);
            }
        }
        if let Some(rep) = silver.payload.get("reproduced").and_then(|v| v.as_u64()) {
            if rep < criteria.min_reproductions {
                return Ok(None);
            }
        } else {
            // No reproduction evidence → cannot qualify as Gold.
            return Ok(None);
        }
        let rec = EvidenceRecord {
            id: format!("{}-gold", silver.id),
            tier: Tier::Gold,
            kind: silver.kind.clone(),
            sequence,
            supported_by: vec![silver.id.clone()],
            payload: silver.payload.clone(),
        };
        self.append(&rec)?;
        Ok(Some(rec))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn tmp() -> PathBuf {
        std::env::temp_dir().join(format!("atlas_evidence_{}", std::process::id()))
    }

    #[test]
    fn tiers_persist_and_read_back() {
        let dir = tmp().join("t1");
        let _ = fs::remove_dir_all(&dir);
        let store = EvidenceStore::open(&dir).unwrap();
        store
            .record_bronze("b1", "trace", 0, json!({"latency_ms": 2.0}))
            .unwrap();
        store
            .record_bronze("b2", "trace", 1, json!({"latency_ms": 2.1}))
            .unwrap();
        assert_eq!(store.read(Tier::Bronze).unwrap().len(), 2);
        assert_eq!(store.read(Tier::Gold).unwrap().len(), 0);
    }

    #[test]
    fn gold_promotion_requires_criteria() {
        let dir = tmp().join("t2");
        let _ = fs::remove_dir_all(&dir);
        let store = EvidenceStore::open(&dir).unwrap();
        let crit = PromotionCriteria::default();

        // Silver without reproduction evidence → not promotable.
        let s1 = store
            .promote_silver(
                "s1",
                "profile",
                0,
                vec!["b1".into()],
                json!({"error": 1e-9}),
            )
            .unwrap();
        assert!(store.try_promote_gold(&s1, &crit, 1).unwrap().is_none());

        // Silver meeting all criteria → promoted.
        let s2 = store
            .promote_silver(
                "s2",
                "profile",
                2,
                vec!["b1".into(), "b2".into()],
                json!({"error": 1e-9, "reproduced": 5}),
            )
            .unwrap();
        let gold = store.try_promote_gold(&s2, &crit, 3).unwrap();
        assert!(gold.is_some());
        assert_eq!(store.read(Tier::Gold).unwrap().len(), 1);

        // High-error silver → not promoted even with reproductions.
        let s3 = store
            .promote_silver(
                "s3",
                "profile",
                4,
                vec!["b1".into()],
                json!({"error": 1.0, "reproduced": 9}),
            )
            .unwrap();
        assert!(store.try_promote_gold(&s3, &crit, 5).unwrap().is_none());
    }
}
