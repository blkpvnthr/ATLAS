//! # atlas-verify
//!
//! Independent scientific verification scaffolding (M9):
//! - [`claims`]: a machine-readable scientific claims registry, each claim tied
//!   to an independent reference method, acceptance criteria, limitations, and
//!   maturity (passing unit tests ≠ sufficient evidence for every claim).
//! - [`evidence`]: versioned, content-addressed (SHA-256) immutable evidence
//!   packages with superseding history.
//! - [`verification`]: the provider-independent verification interface and
//!   verdicts, an ATLAS-internal local contract harness, and the STRIX
//!   integration contract — with actual independent STRIX verification honestly
//!   classified **PENDING** (never fabricated).
//!
//! This distinguishes **internal ATLAS qualification** from **independent
//! (STRIX/GLACIAL) qualification**: the local harness can mark a claim internally
//! verified, but Gold / independently-verified status requires genuine external
//! verification, which is not performed here.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod claims;
pub mod evidence;
pub mod verification;

pub use claims::{Claim, ClaimKind, ClaimsRegistry, Maturity};
pub use evidence::{EvidenceArtifact, EvidenceBuilder, EvidencePackage};
pub use verification::{
    local_verify, submit_to_strix, Evaluator, StrixAssessment, StrixStatus, Verdict,
    VerificationVerdict,
};
