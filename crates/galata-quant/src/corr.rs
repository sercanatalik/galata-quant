//! **The correlation step** of the fitted covariance: CCC and DCC on the
//! margins' standardised returns, and Σ assembled from each margin's
//! variance and R (`port-fitted-covariance-to-rust`, design D1).
//!
//! galata-research's `gr.models.corr` at given parameters, held at 1e-12:
//!
//! - **CCC** (Bollerslev 1990): Q̄ = zᵀz / T, the uncentred second moment;
//!   R̄ = Q̄ normalised; a = b = 0, so Rₜ = R̄ throughout.
//! - **DCC** (Engle 2002): Q₀ = Q̄, Qₜ₊₁ = (1 − a − b)Q̄ + a zₜzₜᵀ + b Qₜ,
//!   Rₜ = Qₜ normalised; (a, b) by Gaussian quasi-likelihood, the
//!   correlation part −½Σ(ln|Rₜ| + zₜᵀRₜ⁻¹zₜ), from research's two starts,
//!   a + b below 0.9999 by construction. The fit is this crate's own
//!   optimiser, so only its likelihood is compared with research's.
//! - **Σ** for the bar after the last: √dᵢ Rᵢⱼ √dⱼ, times the target bar's
//!   seasonal factors fᵢfⱼ when the returns were deseasonalised.

use nalgebra::DMatrix;

use crate::Refused;
use crate::optimise::{self, Options};
use crate::sum;

/// Q normalised to unit diagonal: Qᵢⱼ / (√Qᵢᵢ √Qⱼⱼ).
pub fn normalise(q: &DMatrix<f64>) -> DMatrix<f64> {
    let n = q.nrows();
    let d: Vec<f64> = (0..n).map(|i| q[(i, i)].sqrt()).collect();
    DMatrix::from_fn(n, n, |i, j| q[(i, j)] / (d[i] * d[j]))
}

/// The uncentred second moment of the rows of `z` (T × N): zᵀz / T.
pub fn second_moment(z: &DMatrix<f64>) -> DMatrix<f64> {
    let t = z.nrows() as f64;
    z.transpose() * z / t
}

/// CCC: Q̄ and R̄.
#[derive(Debug, Clone)]
pub struct Ccc {
    /// zᵀz / T.
    pub qbar: DMatrix<f64>,
    /// Q̄ normalised: the constant correlation.
    pub rbar: DMatrix<f64>,
}

/// CCC from standardised returns (T × N, N ≥ 2).
pub fn ccc(z: &DMatrix<f64>) -> Result<Ccc, Refused> {
    if z.ncols() < 2 || z.nrows() == 0 {
        return Err(Refused::new(format!(
            "a correlation needs two series or more and a return; z has shape ({}, {})",
            z.nrows(),
            z.ncols()
        )));
    }
    let qbar = second_moment(z);
    let rbar = normalise(&qbar);
    Ok(Ccc { qbar, rbar })
}

/// DCC's Rₜ for t = 0 … T: R₀ from Q̄, and row t built from z through t − 1,
/// so the last is the forecast after the last z. With a = b = 0 every Rₜ is
/// R̄ (CCC).
pub fn dcc_path(z: &DMatrix<f64>, a: f64, b: f64, qbar: &DMatrix<f64>) -> Vec<DMatrix<f64>> {
    let (t_len, n) = (z.nrows(), z.ncols());
    let mut q = qbar.clone();
    let mut out = Vec::with_capacity(t_len + 1);
    out.push(normalise(&q));
    let base = qbar * (1.0 - a - b);
    for t in 0..t_len {
        let next = DMatrix::from_fn(n, n, |i, j| {
            base[(i, j)] + a * (z[(t, i)] * z[(t, j)]) + b * q[(i, j)]
        });
        q = next;
        out.push(normalise(&q));
    }
    out
}

/// The correlation part of the Gaussian quasi-likelihood over t = 0 … T − 1,
/// −½Σₜ(ln|Rₜ| + zₜᵀRₜ⁻¹zₜ); −∞ where an Rₜ is not positive definite.
pub fn dcc_loglik(z: &DMatrix<f64>, a: f64, b: f64, qbar: &DMatrix<f64>) -> f64 {
    let path = dcc_path(z, a, b, qbar);
    let t_len = z.nrows();
    let mut logdets = Vec::with_capacity(t_len);
    let mut quads = Vec::with_capacity(t_len);
    for (t, r) in path.iter().take(t_len).enumerate() {
        let Some(chol) = r.clone().cholesky() else {
            return f64::NEG_INFINITY;
        };
        let l = chol.l();
        logdets.push(2.0 * (0..l.nrows()).map(|i| l[(i, i)].ln()).sum::<f64>());
        let zt = z.row(t).transpose();
        let solved = chol.solve(&zt);
        quads.push(zt.dot(&solved));
    }
    -0.5 * (sum::pairwise(&logdets) + sum::pairwise(&quads))
}

/// research's starts for (a, b), and the ceiling on a + b.
const STARTS: [(f64, f64); 2] = [(0.02, 0.95), (0.05, 0.90)];
const SMAX: f64 = 0.9999;

fn expit(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn ab(theta: &[f64]) -> (f64, f64) {
    let (s, u) = (SMAX * expit(theta[0]), expit(theta[1]));
    (s * u, s * (1.0 - u))
}

fn theta(a: f64, b: f64) -> [f64; 2] {
    let (s, u) = ((a + b) / SMAX, a / (a + b));
    [(s / (1.0 - s)).ln(), (u / (1.0 - u)).ln()]
}

/// DCC's fit.
#[derive(Debug, Clone)]
pub struct Dcc {
    /// The news parameter.
    pub a: f64,
    /// The memory parameter.
    pub b: f64,
    /// The target, zᵀz / T.
    pub qbar: DMatrix<f64>,
    /// The correlation likelihood at (a, b).
    pub loglik: f64,
    /// Whether the better start's search met a stopping rule.
    pub converged: bool,
}

/// (a, b) by Gaussian QML from research's two starts, the better kept.
pub fn dcc(z: &DMatrix<f64>) -> Result<Dcc, Refused> {
    let qbar = ccc(z)?.qbar;
    let t_len = z.nrows() as f64;
    let inf = f64::INFINITY;
    let mut best: Option<Dcc> = None;
    for (a0, b0) in STARTS {
        let objective = |th: &[f64]| {
            let (a, b) = ab(th);
            let v = dcc_loglik(z, a, b, &qbar);
            if v.is_finite() { -v / t_len } else { 1e10 }
        };
        let found = optimise::minimise(
            objective,
            &theta(a0, b0),
            &[-inf, -inf],
            &[inf, inf],
            Options::default(),
        );
        let (a, b) = ab(&found.x);
        let loglik = dcc_loglik(z, a, b, &qbar);
        if best.as_ref().is_none_or(|d| loglik > d.loglik) {
            best = Some(Dcc {
                a,
                b,
                qbar: qbar.clone(),
                loglik,
                converged: found.converged,
            });
        }
    }
    Ok(best.expect("two starts"))
}

/// Σ of the next bar: √dᵢ Rᵢⱼ √dⱼ, times fᵢ fⱼ when `factors` are given
/// (each margin's seasonal factor at the target bar).
pub fn sigma(d: &[f64], r: &DMatrix<f64>, factors: Option<&[f64]>) -> DMatrix<f64> {
    let n = d.len();
    let sd: Vec<f64> = d.iter().map(|v| v.sqrt()).collect();
    DMatrix::from_fn(n, n, |i, j| {
        let s = sd[i] * r[(i, j)] * sd[j];
        match factors {
            Some(f) => s * f[i] * f[j],
            None => s,
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ccc_keeps_one_correlation_throughout() {
        let z = DMatrix::from_row_slice(4, 2, &[1.0, 0.5, -0.3, 0.2, 0.8, 1.1, -1.2, -0.4]);
        let c = ccc(&z).unwrap();
        let path = dcc_path(&z, 0.0, 0.0, &c.qbar);
        for r in &path {
            assert_eq!(r, &c.rbar);
        }
        // Qᵢᵢ / (√Qᵢᵢ √Qᵢᵢ): one ulp from 1 at most, as in numpy.
        assert!((c.rbar[(0, 0)] - 1.0).abs() <= f64::EPSILON);
        assert!((c.rbar[(1, 1)] - 1.0).abs() <= f64::EPSILON);
    }

    #[test]
    fn one_series_is_refused() {
        let z = DMatrix::from_row_slice(2, 1, &[1.0, 2.0]);
        assert!(ccc(&z).is_err());
    }
}
