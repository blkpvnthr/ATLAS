//! Numeric aliases and tolerances shared across ATLAS.

use num_complex::Complex;

/// The canonical complex scalar for ATLAS: IEEE-754 double precision.
pub type Complex64 = Complex<f64>;

/// Default absolute tolerance for numerical equality checks (statevector
/// normalization, energy equivalence, probability sums).
pub const TOL: f64 = 1e-9;

/// Tighter tolerance used for exact analytic-circuit comparisons.
pub const TOL_TIGHT: f64 = 1e-12;

/// Returns true if two reals are equal within `tol`.
#[inline]
pub fn approx_eq(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol
}

/// Returns true if two complex numbers are equal within `tol` (component-wise
/// via magnitude of the difference).
#[inline]
pub fn approx_eq_c(a: Complex64, b: Complex64, tol: f64) -> bool {
    (a - b).norm() <= tol
}
