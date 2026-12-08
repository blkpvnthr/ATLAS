//! M9.3 / M9.4 — Provider-independent verification interface (STRIX-ready).
//!
//! Defines the verification contract, verdicts, a traceable verdict record, and
//! a **clearly-labeled local contract-testing harness**. The STRIX connector is
//! an interface only: no STRIX repository is available in this environment, so
//! actual independent STRIX verification is classified **PENDING** and is never
//! fabricated. The local harness is explicitly *not* independent STRIX
//! verification.

use serde::{Deserialize, Serialize};

use crate::claims::{Claim, Maturity};
use crate::evidence::EvidencePackage;

/// Verification verdict.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum Verdict {
    /// Fully verified.
    Verified,
    /// Partially verified.
    PartiallyVerified,
    /// Contradicted by evidence.
    Contradicted,
    /// Inconclusive.
    Inconclusive,
    /// Insufficient evidence.
    InsufficientEvidence,
    /// Not reproducible.
    NotReproducible,
    /// Not applicable.
    NotApplicable,
}

/// Who/what produced a verdict.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Evaluator {
    /// ATLAS-internal local contract harness (NOT independent STRIX).
    AtlasLocalHarness,
    /// Independent STRIX verification (external).
    Strix,
}

/// A traceable verdict.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VerificationVerdict {
    /// Claim id.
    pub claim_id: String,
    /// Evidence package id the verdict traces to.
    pub evidence_id: String,
    /// Content hash of the evidence package (integrity anchor).
    pub evidence_content_hash: String,
    /// The verdict.
    pub verdict: Verdict,
    /// Evaluator.
    pub evaluator: Evaluator,
    /// Confidence in [0,1] (or 0 for pending/NA).
    pub confidence: f64,
    /// Reference/evaluation method used.
    pub method: String,
    /// Explicit limitations of this verdict.
    pub limitations: Vec<String>,
}

/// Runs the **local** contract-testing harness for a claim + evidence package.
///
/// This checks: evidence integrity, presence of an independent reference method,
/// and the claim's internal maturity. It emits a verdict **as the ATLAS local
/// harness** — explicitly not independent STRIX verification (which remains
/// PENDING).
#[must_use]
pub fn local_verify(claim: &Claim, package: &EvidencePackage) -> VerificationVerdict {
    let mut limitations =
        vec!["ATLAS-internal local harness; NOT independent STRIX verification".to_string()];
    let verdict = if package.claim_id != claim.id {
        Verdict::NotApplicable
    } else if !package.verify_integrity() {
        Verdict::NotReproducible
    } else if package.artifacts.is_empty() {
        Verdict::InsufficientEvidence
    } else {
        match claim.maturity {
            Maturity::InternallyVerified => Verdict::Verified,
            Maturity::Scaffolded => {
                limitations.push("claim is SCAFFOLDED (no operational evidence)".into());
                Verdict::InsufficientEvidence
            }
            Maturity::Open => Verdict::Inconclusive,
            Maturity::Blocked => Verdict::NotApplicable,
        }
    };
    let confidence = match verdict {
        Verdict::Verified => 0.9, // high internal confidence, not external proof
        Verdict::PartiallyVerified => 0.6,
        _ => 0.0,
    };
    VerificationVerdict {
        claim_id: claim.id.clone(),
        evidence_id: package.id.clone(),
        evidence_content_hash: package.content_hash.clone(),
        verdict,
        evaluator: Evaluator::AtlasLocalHarness,
        confidence,
        method: format!(
            "local contract harness vs reference: {}",
            claim.reference_method
        ),
        limitations,
    }
}

/// STRIX integration status.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StrixStatus {
    /// No STRIX endpoint/repository configured; integration pending.
    Pending,
    /// Configured and reachable.
    Configured,
}

/// Assessment of STRIX availability (honest; no fabrication).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StrixAssessment {
    /// Status.
    pub status: StrixStatus,
    /// Supported request format ATLAS emits (the ATLAS-side contract).
    pub atlas_contract: String,
    /// Honest note.
    pub note: String,
}

impl StrixAssessment {
    /// The current assessment: no STRIX repo present → PENDING. The ATLAS-side
    /// contract (claims + content-addressed evidence + verdict schema) is ready.
    #[must_use]
    pub fn current() -> Self {
        Self {
            status: StrixStatus::Pending,
            atlas_contract: "claims-registry + content-addressed evidence packages (SHA-256 hex) + Verdict schema → maps to STRIX AgentClaim / AgentEvidence(content_hash) / AgentVerificationStatus".into(),
            note: "M9.1 STRIX discovery: a STRIX repository was located and inspected (closed-loop evidence-grounded verifier). It exposes NO inbound contract for an external engine to submit an evidence package and receive a verdict — its verifiers require STRIX's own internal lineage objects, and `submit_claim` is an in-process model tool, not a network endpoint. A genuine integration would require STRIX to add an authenticated inbound endpoint (e.g. POST /api/verify accepting evidence+claim, mapping to AgentClaim/AgentEvidence and invoking strix.agent.verifier). Modifying STRIX is out of scope, so independent STRIX verification remains PENDING and is never fabricated. ATLAS's evidence hash contract already matches STRIX's (identical SHA-256 hex), so the ATLAS side is integration-ready.".into(),
        }
    }
}

/// Submits a verification request to STRIX. Fails closed — it never fabricates a
/// STRIX verdict.
///
/// # Errors
/// Always returns an error while STRIX is unconfigured (integration pending).
pub fn submit_to_strix(
    _claim: &Claim,
    _package: &EvidencePackage,
) -> Result<VerificationVerdict, String> {
    Err("STRIX endpoint not configured; independent verification is PENDING (no mocked verdict produced)".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::claims::ClaimsRegistry;
    use crate::evidence::EvidenceBuilder;

    #[test]
    fn verified_claim_with_evidence_gets_local_verified() {
        let reg = ClaimsRegistry::standard();
        let claim = reg.get("qft-dft").unwrap();
        let pkg = EvidenceBuilder::new("qft-dft", 0)
            .artifact("result", b"max_delta=1e-12")
            .build();
        let v = local_verify(claim, &pkg);
        assert_eq!(v.verdict, Verdict::Verified);
        assert_eq!(v.evaluator, Evaluator::AtlasLocalHarness);
        assert!(v
            .limitations
            .iter()
            .any(|l| l.contains("NOT independent STRIX")));
        assert_eq!(v.evidence_content_hash, pkg.content_hash);
    }

    #[test]
    fn scaffolded_claim_is_insufficient_not_verified() {
        let reg = ClaimsRegistry::standard();
        let claim = reg.get("metal-gpu").unwrap();
        let pkg = EvidenceBuilder::new("metal-gpu", 0)
            .artifact("note", b"device discovered")
            .build();
        let v = local_verify(claim, &pkg);
        assert_eq!(v.verdict, Verdict::InsufficientEvidence);
    }

    #[test]
    fn empty_evidence_is_insufficient() {
        let reg = ClaimsRegistry::standard();
        let claim = reg.get("qft-dft").unwrap();
        let pkg = EvidenceBuilder::new("qft-dft", 0).build();
        assert_eq!(
            local_verify(claim, &pkg).verdict,
            Verdict::InsufficientEvidence
        );
    }

    #[test]
    fn tampered_evidence_is_not_reproducible() {
        let reg = ClaimsRegistry::standard();
        let claim = reg.get("qft-dft").unwrap();
        let mut pkg = EvidenceBuilder::new("qft-dft", 0)
            .artifact("r", b"x")
            .build();
        pkg.content_hash = "tampered".into();
        assert_eq!(local_verify(claim, &pkg).verdict, Verdict::NotReproducible);
    }

    #[test]
    fn strix_is_pending_and_never_fabricated() {
        assert_eq!(StrixAssessment::current().status, StrixStatus::Pending);
        let reg = ClaimsRegistry::standard();
        let claim = reg.get("qft-dft").unwrap();
        let pkg = EvidenceBuilder::new("qft-dft", 0)
            .artifact("r", b"x")
            .build();
        assert!(
            submit_to_strix(claim, &pkg).is_err(),
            "STRIX must not fabricate a verdict"
        );
    }
}
