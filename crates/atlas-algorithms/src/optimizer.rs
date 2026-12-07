//! A deterministic derivative-free optimizer (Nelder–Mead downhill simplex).
//!
//! QAOA's outer loop must be reproducible for deterministic replay, so we avoid
//! any RNG. Nelder–Mead is seeded from an explicit initial point and a fixed
//! simplex, making the whole trajectory a pure function of its inputs.

/// Result of an optimization run.
#[derive(Debug, Clone)]
pub struct OptimizeResult {
    /// Best point found.
    pub x: Vec<f64>,
    /// Objective value at `x`.
    pub value: f64,
    /// Number of objective evaluations performed.
    pub evaluations: usize,
}

/// Minimizes `f` starting from `x0` using Nelder–Mead.
///
/// - `step`: initial simplex edge length per dimension.
/// - `max_iters`: maximum simplex iterations.
/// - `tol`: convergence tolerance on the spread of simplex objective values.
pub fn nelder_mead<F>(mut f: F, x0: &[f64], step: f64, max_iters: usize, tol: f64) -> OptimizeResult
where
    F: FnMut(&[f64]) -> f64,
{
    let n = x0.len();
    assert!(n > 0, "optimization requires at least one dimension");

    // Standard Nelder–Mead coefficients.
    let (alpha, gamma, rho, sigma) = (1.0, 2.0, 0.5, 0.5);

    let mut evals = 0usize;
    let mut eval = |x: &[f64], evals: &mut usize| {
        *evals += 1;
        f(x)
    };

    // Build the initial simplex: x0 and x0 + step·e_i.
    let mut simplex: Vec<Vec<f64>> = Vec::with_capacity(n + 1);
    simplex.push(x0.to_vec());
    for i in 0..n {
        let mut p = x0.to_vec();
        p[i] += step;
        simplex.push(p);
    }
    let mut fvals: Vec<f64> = simplex.iter().map(|p| eval(p, &mut evals)).collect();

    for _ in 0..max_iters {
        // Order simplex by objective (ascending).
        let mut order: Vec<usize> = (0..=n).collect();
        order.sort_by(|&a, &b| fvals[a].partial_cmp(&fvals[b]).unwrap());
        let reordered: Vec<Vec<f64>> = order.iter().map(|&i| simplex[i].clone()).collect();
        let reordered_f: Vec<f64> = order.iter().map(|&i| fvals[i]).collect();
        simplex = reordered;
        fvals = reordered_f;

        // Convergence check: spread of objective values.
        let spread = (fvals[n] - fvals[0]).abs();
        if spread < tol {
            break;
        }

        // Centroid of all but the worst point.
        let mut centroid = vec![0.0; n];
        for p in simplex.iter().take(n) {
            for (c, &pi) in centroid.iter_mut().zip(p.iter()) {
                *c += pi;
            }
        }
        for c in &mut centroid {
            *c /= n as f64;
        }

        // Reflection.
        let worst = &simplex[n];
        let reflected: Vec<f64> = centroid
            .iter()
            .zip(worst)
            .map(|(c, w)| c + alpha * (c - w))
            .collect();
        let fr = eval(&reflected, &mut evals);

        if fr < fvals[0] {
            // Expansion.
            let expanded: Vec<f64> = centroid
                .iter()
                .zip(&reflected)
                .map(|(c, r)| c + gamma * (r - c))
                .collect();
            let fe = eval(&expanded, &mut evals);
            if fe < fr {
                simplex[n] = expanded;
                fvals[n] = fe;
            } else {
                simplex[n] = reflected;
                fvals[n] = fr;
            }
        } else if fr < fvals[n - 1] {
            // Accept reflection.
            simplex[n] = reflected;
            fvals[n] = fr;
        } else {
            // Contraction.
            let worst = &simplex[n];
            let contracted: Vec<f64> = centroid
                .iter()
                .zip(worst)
                .map(|(c, w)| c + rho * (w - c))
                .collect();
            let fc = eval(&contracted, &mut evals);
            if fc < fvals[n] {
                simplex[n] = contracted;
                fvals[n] = fc;
            } else {
                // Shrink toward the best point.
                let best = simplex[0].clone();
                for i in 1..=n {
                    for d in 0..n {
                        simplex[i][d] = best[d] + sigma * (simplex[i][d] - best[d]);
                    }
                    fvals[i] = eval(&simplex[i], &mut evals);
                }
            }
        }
    }

    // Return the best vertex.
    let mut best = 0usize;
    for i in 1..=n {
        if fvals[i] < fvals[best] {
            best = i;
        }
    }
    OptimizeResult {
        x: simplex[best].clone(),
        value: fvals[best],
        evaluations: evals,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn minimizes_quadratic_bowl() {
        // f(x,y) = (x-3)^2 + (y+1)^2, minimum at (3,-1), value 0.
        let f = |p: &[f64]| (p[0] - 3.0).powi(2) + (p[1] + 1.0).powi(2);
        let res = nelder_mead(f, &[0.0, 0.0], 0.5, 500, 1e-12);
        assert!(res.value < 1e-8, "value {}", res.value);
        assert!((res.x[0] - 3.0).abs() < 1e-4, "x={:?}", res.x);
        assert!((res.x[1] + 1.0).abs() < 1e-4, "x={:?}", res.x);
    }

    #[test]
    fn is_deterministic() {
        let f = |p: &[f64]| (p[0] - 1.5).powi(2) + (p[1] - 2.5).powi(2) + 0.3 * p[0] * p[1];
        let a = nelder_mead(f, &[0.0, 0.0], 0.4, 300, 1e-12);
        let b = nelder_mead(f, &[0.0, 0.0], 0.4, 300, 1e-12);
        assert_eq!(a.x, b.x);
        assert_eq!(a.value, b.value);
        assert_eq!(a.evaluations, b.evaluations);
    }
}
