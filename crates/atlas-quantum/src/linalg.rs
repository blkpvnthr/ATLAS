//! Minimal numerical linear algebra for small dense matrices.
//!
//! Entanglement entropy needs the eigenvalues of a (small) Hermitian reduced
//! density matrix. Rather than implement complex Jacobi rotations, we use the
//! standard real embedding: a Hermitian `H = A + iB` (A real symmetric, B real
//! antisymmetric) has the same eigenvalues as the real symmetric `2N×2N`
//! matrix `[[A, -B], [B, A]]`, **each eigenvalue appearing twice**. We then run
//! a classic cyclic Jacobi eigenvalue sweep on that real symmetric matrix.

use atlas_core::Complex64;

/// Computes eigenvalues of a real symmetric matrix via cyclic Jacobi rotations.
///
/// Returns eigenvalues in ascending order. The input is consumed as a flat
/// row-major `n×n` buffer.
#[must_use]
pub fn jacobi_eigenvalues_symmetric(mut a: Vec<f64>, n: usize) -> Vec<f64> {
    assert_eq!(a.len(), n * n, "matrix buffer size mismatch");
    if n == 0 {
        return Vec::new();
    }
    let idx = |i: usize, j: usize| i * n + j;
    let max_sweeps = 200;
    for _ in 0..max_sweeps {
        // Off-diagonal Frobenius norm.
        let mut off = 0.0;
        for p in 0..n {
            for q in (p + 1)..n {
                off += a[idx(p, q)] * a[idx(p, q)];
            }
        }
        if off.sqrt() <= 1e-15 {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[idx(p, q)];
                if apq.abs() <= 1e-300 {
                    continue;
                }
                let app = a[idx(p, p)];
                let aqq = a[idx(q, q)];
                let diff = aqq - app;
                // Numerically stable tangent of the Jacobi rotation angle.
                let t = if apq.abs() < 1e-30 * diff.abs() {
                    apq / diff
                } else {
                    let theta = diff / (2.0 * apq);
                    let sign = if theta >= 0.0 { 1.0 } else { -1.0 };
                    sign / (theta.abs() + (theta * theta + 1.0).sqrt())
                };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                // Apply J^T A J (two-sided rotation in the (p,q) plane).
                for k in 0..n {
                    let akp = a[idx(k, p)];
                    let akq = a[idx(k, q)];
                    a[idx(k, p)] = c * akp - s * akq;
                    a[idx(k, q)] = s * akp + c * akq;
                }
                for k in 0..n {
                    let apk = a[idx(p, k)];
                    let aqk = a[idx(q, k)];
                    a[idx(p, k)] = c * apk - s * aqk;
                    a[idx(q, k)] = s * apk + c * aqk;
                }
            }
        }
    }
    let mut eig: Vec<f64> = (0..n).map(|i| a[idx(i, i)]).collect();
    eig.sort_by(|x, y| x.partial_cmp(y).unwrap());
    eig
}

/// Eigenvalues of a Hermitian matrix given as a row-major `n×n` complex buffer.
///
/// Returns `n` real eigenvalues in ascending order. Uses the real `2n×2n`
/// symmetric embedding, whose eigenvalues are those of the Hermitian matrix,
/// each doubled; we return one representative per pair.
#[must_use]
pub fn hermitian_eigenvalues(h: &[Complex64], n: usize) -> Vec<f64> {
    assert_eq!(h.len(), n * n, "matrix buffer size mismatch");
    if n == 0 {
        return Vec::new();
    }
    let m = 2 * n;
    let mut big = vec![0.0f64; m * m];
    let at = |i: usize, j: usize| i * m + j;
    for i in 0..n {
        for j in 0..n {
            let z = h[i * n + j];
            let a = z.re; // symmetric part
            let b = z.im; // antisymmetric part
                          // [[A, -B], [B, A]]
            big[at(i, j)] = a;
            big[at(i + n, j + n)] = a;
            big[at(i, j + n)] = -b;
            big[at(i + n, j)] = b;
        }
    }
    let all = jacobi_eigenvalues_symmetric(big, m);
    // Eigenvalues come in identical pairs (ascending). Take every second one.
    let mut out = Vec::with_capacity(n);
    let mut i = 0;
    while i < all.len() {
        out.push(all[i]);
        i += 2;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use atlas_core::Complex64;

    #[test]
    fn diagonal_matrix_eigenvalues() {
        let a = vec![3.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 2.0];
        let eig = jacobi_eigenvalues_symmetric(a, 3);
        assert!((eig[0] - 1.0).abs() < 1e-10);
        assert!((eig[1] - 2.0).abs() < 1e-10);
        assert!((eig[2] - 3.0).abs() < 1e-10);
    }

    #[test]
    fn symmetric_2x2_known_eigenvalues() {
        // [[2,1],[1,2]] -> eigenvalues 1 and 3.
        let a = vec![2.0, 1.0, 1.0, 2.0];
        let eig = jacobi_eigenvalues_symmetric(a, 2);
        assert!((eig[0] - 1.0).abs() < 1e-10, "{eig:?}");
        assert!((eig[1] - 3.0).abs() < 1e-10, "{eig:?}");
    }

    #[test]
    fn hermitian_2x2_with_imaginary_offdiagonal() {
        // [[1, i],[-i, 1]] is Hermitian; eigenvalues are 0 and 2.
        let i = Complex64::new(0.0, 1.0);
        let one = Complex64::new(1.0, 0.0);
        let h = vec![one, i, -i, one];
        let eig = hermitian_eigenvalues(&h, 2);
        assert!((eig[0] - 0.0).abs() < 1e-9, "{eig:?}");
        assert!((eig[1] - 2.0).abs() < 1e-9, "{eig:?}");
    }

    #[test]
    fn maximally_mixed_qubit_has_half_half_eigenvalues() {
        // rho = I/2.
        let half = Complex64::new(0.5, 0.0);
        let zero = Complex64::new(0.0, 0.0);
        let h = vec![half, zero, zero, half];
        let eig = hermitian_eigenvalues(&h, 2);
        assert!((eig[0] - 0.5).abs() < 1e-10);
        assert!((eig[1] - 0.5).abs() < 1e-10);
    }
}
