//! # atlas-sim
//!
//! Resource-aware simulation representations (M8): a bounded density-matrix
//! reference ([`density_matrix`]), a simulation-representation registry with
//! autonomous selection and per-representation memory admission
//! ([`representation`]), and hardware capability discovery ([`hw`]).
//!
//! The exact statevector (in `atlas-quantum`) remains the double-precision
//! reference; this crate adds representations and the metadata to choose among
//! them under memory/accuracy constraints. MPS / tensor-network representations
//! are classified SCAFFOLDED (require a complex SVD not yet implemented).

// `deny` (not `forbid`) so the macOS-only Metal GPU backend can locally
// `#[allow(unsafe_code)]` for its FFI buffer read-back; all other code is
// unsafe-free.
#![deny(unsafe_code)]
#![warn(missing_docs)]

pub mod density_matrix;
pub mod dispatch;
pub mod hw;
#[cfg(target_os = "macos")]
pub mod metal_backend;
pub mod mps;
pub mod precision;
pub mod representation;

pub use density_matrix::DensityMatrix;
pub use hw::{detect_hardware, HardwareProfile};
#[cfg(target_os = "macos")]
pub use metal_backend::MetalSimulator;
pub use mps::{svd, CMatrix, Mps, MpsError};
pub use representation::{
    admit, select_representation, MemoryEstimate, Representation, RepresentationChoice,
};
