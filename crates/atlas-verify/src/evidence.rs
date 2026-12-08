//! M9.2 — Versioned, content-addressed scientific evidence packaging.
//!
//! Evidence packages bundle artifacts (workload defs, circuits, seeds, backend
//! ids, measurements, classical references, negative results, reproduction
//! commands). Each artifact is SHA-256 hashed and the package has a content hash
//! over its artifacts + metadata, giving cryptographic integrity. Packages are
//! **immutable**: corrections are recorded as *superseding* packages (history is
//! preserved, never rewritten).

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// A single hashed artifact.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvidenceArtifact {
    /// Logical name.
    pub name: String,
    /// SHA-256 hex digest of the content.
    pub sha256: String,
    /// Byte length.
    pub bytes: usize,
}

fn hex_digest(data: &[u8]) -> String {
    let d = Sha256::digest(data);
    d.iter().map(|b| format!("{b:02x}")).collect()
}

/// An immutable, content-addressed evidence package.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvidencePackage {
    /// Package id.
    pub id: String,
    /// The claim this evidence supports.
    pub claim_id: String,
    /// Monotonic sequence (deterministic ordering).
    pub sequence: u64,
    /// Artifacts (sorted by name for a stable content hash).
    pub artifacts: Vec<EvidenceArtifact>,
    /// Content hash over `(claim_id, sequence, sorted artifact digests)`.
    pub content_hash: String,
    /// If this package supersedes an earlier one, its id.
    pub supersedes: Option<String>,
    /// If this package has been superseded, the superseding id.
    pub superseded_by: Option<String>,
}

/// Builder for an evidence package.
#[derive(Debug, Default)]
pub struct EvidenceBuilder {
    claim_id: String,
    sequence: u64,
    artifacts: Vec<EvidenceArtifact>,
    supersedes: Option<String>,
}

impl EvidenceBuilder {
    /// New builder for a claim.
    #[must_use]
    pub fn new(claim_id: &str, sequence: u64) -> Self {
        Self {
            claim_id: claim_id.into(),
            sequence,
            artifacts: Vec::new(),
            supersedes: None,
        }
    }

    /// Adds an artifact (hashed immediately).
    #[must_use]
    pub fn artifact(mut self, name: &str, data: &[u8]) -> Self {
        self.artifacts.push(EvidenceArtifact {
            name: name.into(),
            sha256: hex_digest(data),
            bytes: data.len(),
        });
        self
    }

    /// Marks this as superseding an earlier package.
    #[must_use]
    pub fn supersedes(mut self, id: &str) -> Self {
        self.supersedes = Some(id.into());
        self
    }

    /// Finalizes into an immutable package with a content hash.
    #[must_use]
    pub fn build(mut self) -> EvidencePackage {
        self.artifacts.sort_by(|a, b| a.name.cmp(&b.name));
        let mut hasher = Sha256::new();
        hasher.update(self.claim_id.as_bytes());
        hasher.update(self.sequence.to_le_bytes());
        for a in &self.artifacts {
            hasher.update(a.name.as_bytes());
            hasher.update(a.sha256.as_bytes());
        }
        let content_hash = hasher
            .finalize()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        let id = format!("evp-{}-{}", self.claim_id, self.sequence);
        EvidencePackage {
            id,
            claim_id: self.claim_id,
            sequence: self.sequence,
            artifacts: self.artifacts,
            content_hash,
            supersedes: self.supersedes,
            superseded_by: None,
        }
    }
}

impl EvidencePackage {
    /// Recomputes and verifies the content hash (integrity check).
    #[must_use]
    pub fn verify_integrity(&self) -> bool {
        let mut hasher = Sha256::new();
        hasher.update(self.claim_id.as_bytes());
        hasher.update(self.sequence.to_le_bytes());
        for a in &self.artifacts {
            hasher.update(a.name.as_bytes());
            hasher.update(a.sha256.as_bytes());
        }
        let recomputed: String = hasher
            .finalize()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        recomputed == self.content_hash
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn package_is_content_addressed_and_integrity_checks() {
        let pkg = EvidenceBuilder::new("qft-dft", 0)
            .artifact("circuit.json", b"{\"n_qubits\":3}")
            .artifact("reference_dft.json", b"[[...]]")
            .artifact("result.json", b"max_delta=1e-12")
            .build();
        assert_eq!(pkg.artifacts.len(), 3);
        assert!(pkg.verify_integrity());
        // Deterministic content hash for identical inputs.
        let pkg2 = EvidenceBuilder::new("qft-dft", 0)
            .artifact("result.json", b"max_delta=1e-12")
            .artifact("circuit.json", b"{\"n_qubits\":3}")
            .artifact("reference_dft.json", b"[[...]]")
            .build();
        assert_eq!(
            pkg.content_hash, pkg2.content_hash,
            "content hash is order-independent"
        );
    }

    #[test]
    fn tampering_is_detected() {
        let mut pkg = EvidenceBuilder::new("c", 1).artifact("a", b"data").build();
        pkg.artifacts[0].sha256 = "deadbeef".into(); // tamper
        assert!(!pkg.verify_integrity());
    }

    #[test]
    fn superseding_preserves_history() {
        let old = EvidenceBuilder::new("c", 1).artifact("a", b"v1").build();
        let new = EvidenceBuilder::new("c", 2)
            .artifact("a", b"v2")
            .supersedes(&old.id)
            .build();
        assert_eq!(new.supersedes.as_deref(), Some(old.id.as_str()));
        assert_ne!(old.content_hash, new.content_hash);
        // Old package is unchanged (immutable) — history preserved.
        assert!(old.verify_integrity());
    }
}
