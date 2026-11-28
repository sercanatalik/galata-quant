//! **What is read from a covariance**: beta, absorption, surprise, turbulence.
//!
//! galata-datawatch's `py/signals/matrix.py`, ported. Each takes Σ as given
//! and symmetrises it, (Σ + Σᵀ)/2, before use; Σ⁻¹ is never formed — a
//! quadratic form goes through the Cholesky factor.
//!
//! - **Beta** to a reference: Σᵢ_B / Σ_BB, Engle's (2016) dynamic
//!   conditional beta with one regressor, and the idiosyncratic share 1 − ρ².
//! - **Absorption ratio** (Kritzman, Li, Page and Rigobon 2011): the first n
//!   eigenvalues' share of the total, of Σ and of ρ.
//! - **Surprise**, conditional: a return vector against the Σ forecast before
//!   it. d = yᵀΣ⁻¹y, χ²_N under the model with Gaussian returns, so its
//!   percentile is the model's check; split by Kinlaw and Turkington (2013)
//!   into magnitude (the correlation-blind mean of squared z) and correlation
//!   surprise, (d/N)/magnitude.
//! - **Turbulence**, historical (Kritzman and Li 2010): the last row of a
//!   sample against that sample's own mean and covariance, and the share of
//!   the sample's rows at or under it.

use nalgebra::{DMatrix, DVector};
use statrs::distribution::{ChiSquared, ContinuousCDF};

use crate::Refused;

/// Under this, a magnitude surprise is zero moves, and a ratio over it is not
/// a figure.
pub const MAGNITUDE_FLOOR: f64 = 1e-12;

fn sym(sigma: &DMatrix<f64>) -> DMatrix<f64> {
    (sigma + sigma.transpose()) / 2.0
}

fn chol(sigma: DMatrix<f64>) -> Result<DMatrix<f64>, Refused> {
    nalgebra::Cholesky::new(sigma)
        .map(|c| c.l())
        .ok_or_else(|| Refused::new("the covariance matrix is not positive definite"))
}

/// yᵀΣ⁻¹y, through the Cholesky factor.
pub fn mahalanobis(y: &[f64], sigma: &DMatrix<f64>) -> Result<f64, Refused> {
    let l = chol(sym(sigma))?;
    let z = l
        .solve_lower_triangular(&DVector::from_column_slice(y))
        .ok_or_else(|| Refused::new("the covariance matrix is not positive definite"))?;
    Ok(z.dot(&z))
}

/// `(ticker, beta, idiosyncratic_share)` for every instrument but the
/// reference, in the instruments' order.
pub fn beta(
    sigma: &DMatrix<f64>,
    tickers: &[String],
    reference: &str,
) -> Result<Vec<(String, f64, f64)>, Refused> {
    let b = tickers
        .iter()
        .position(|t| t == reference)
        .ok_or_else(|| Refused::new(format!("{reference} is not among the instruments")))?;
    let s = sym(sigma);
    if s[(b, b)] <= 0.0 {
        return Err(Refused::new(format!(
            "{reference}'s variance is not positive"
        )));
    }
    Ok(tickers
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != b)
        .map(|(i, t)| {
            let rho2 = s[(i, b)].powi(2) / (s[(i, i)] * s[(b, b)]);
            (t.clone(), s[(i, b)] / s[(b, b)], 1.0 - rho2)
        })
        .collect())
}

/// `(covariance_ar, correlation_ar)`: the first `n` eigenvalues' share of the
/// total, of Σ and of ρ.
pub fn absorption(sigma: &DMatrix<f64>, n: usize) -> Result<(f64, f64), Refused> {
    let s = sym(sigma);
    let d: Vec<f64> = (0..s.nrows()).map(|i| s[(i, i)].sqrt()).collect();
    // As the Python: `d <= 0`, so a NaN (a negative variance's root) passes
    // here and shows as NaN in the ratio rather than as a refusal.
    if d.iter().any(|x| *x <= 0.0) {
        return Err(Refused::new("a variance is not positive"));
    }
    let mut r = DMatrix::from_fn(s.nrows(), s.ncols(), |i, j| s[(i, j)] / (d[i] * d[j]));
    r.fill_diagonal(1.0);
    let top = |m: DMatrix<f64>| -> f64 {
        let mut e: Vec<f64> = m.symmetric_eigenvalues().iter().copied().collect();
        e.sort_by(|a, b| b.total_cmp(a));
        e.iter().take(n).sum()
    };
    let trace = s.trace();
    let k = d.len() as f64;
    Ok((top(s) / trace, top(r) / k))
}

/// The surprise of a return vector against a Σ.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Surprise {
    /// yᵀΣ⁻¹y.
    pub mahalanobis: f64,
    /// Its χ²_N percentile.
    pub chi2_percentile: f64,
    /// The mean of squared z, correlation-blind.
    pub magnitude_surprise: f64,
    /// (d/N)/magnitude; `None` when the magnitude is under the floor.
    pub correlation_surprise: Option<f64>,
}

/// The last bar's returns against the forecast before it.
pub fn surprise(y: &[f64], sigma: &DMatrix<f64>) -> Result<Surprise, Refused> {
    let s = sym(sigma);
    let n = y.len();
    let d = mahalanobis(y, &s)?;
    let magnitude = y
        .iter()
        .enumerate()
        .map(|(i, v)| v * v / s[(i, i)])
        .sum::<f64>()
        / n as f64;
    let chi2 = ChiSquared::new(n as f64)
        .map_err(|e| Refused::new(format!("no χ² with {n} degrees of freedom: {e}")))?;
    Ok(Surprise {
        mahalanobis: d,
        chi2_percentile: chi2.cdf(d),
        magnitude_surprise: magnitude,
        correlation_surprise: (magnitude > MAGNITUDE_FLOOR).then(|| (d / n as f64) / magnitude),
    })
}

/// `(turbulence, percentile)` of the last row of a row-major (rows × width)
/// sample, against the sample's own mean and covariance (n − 1 denominator).
pub fn turbulence(values: &[f64], rows: usize, width: usize) -> Result<(f64, f64), Refused> {
    if rows <= width {
        return Err(Refused::new(format!(
            "{rows} joint returns cannot estimate a {width}×{width} covariance"
        )));
    }
    let x = DMatrix::from_row_slice(rows, width, values);
    let mu: Vec<f64> = (0..width)
        .map(|j| x.column(j).sum() / rows as f64)
        .collect();
    let centred = DMatrix::from_fn(rows, width, |i, j| x[(i, j)] - mu[j]);
    let cov = (centred.transpose() * &centred) / (rows as f64 - 1.0);
    let l = chol(sym(&cov))?;
    let z = l
        .solve_lower_triangular(&centred.transpose())
        .ok_or_else(|| Refused::new("the covariance matrix is not positive definite"))?;
    let d: Vec<f64> = (0..rows).map(|c| z.column(c).norm_squared()).collect();
    let last = d[rows - 1];
    let at_or_under = d.iter().filter(|v| **v <= last).count();
    Ok((last, at_or_under as f64 / rows as f64))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn beta_of_the_reference_to_itself_is_not_written() {
        let s = DMatrix::from_row_slice(3, 3, &[4.0, 2.0, 1.0, 2.0, 9.0, 3.0, 1.0, 3.0, 16.0]);
        let b = beta(&s, &names(&["BTC", "ETH", "SOL"]), "BTC").unwrap();
        assert_eq!(
            b.iter().map(|r| r.0.as_str()).collect::<Vec<_>>(),
            vec!["ETH", "SOL"]
        );
        assert_eq!(b[0].1, 2.0 / 4.0);
        assert_eq!(b[0].2, 1.0 - 4.0 / (9.0 * 4.0));
    }

    #[test]
    fn a_reference_that_is_not_there_is_refused() {
        let s = DMatrix::<f64>::identity(2, 2);
        let e = beta(&s, &names(&["ETH", "SOL"]), "BTC").unwrap_err();
        assert_eq!(e.reason, "BTC is not among the instruments");
    }

    #[test]
    fn turbulence_needs_more_rows_than_instruments() {
        let e = turbulence(&[0.0; 45], 5, 9).unwrap_err();
        assert_eq!(e.reason, "5 joint returns cannot estimate a 9×9 covariance");
    }

    #[test]
    fn the_identity_absorbs_one_nth_and_surprises_by_the_squared_norm() {
        let s = DMatrix::<f64>::identity(4, 4);
        assert_eq!(absorption(&s, 1).unwrap(), (0.25, 0.25));
        let sp = surprise(&[1.0, 0.0, 0.0, 0.0], &s).unwrap();
        assert_eq!(sp.mahalanobis, 1.0);
        assert_eq!(sp.magnitude_surprise, 0.25);
        assert!((sp.correlation_surprise.unwrap() - 1.0).abs() < 1e-15);
    }

    #[test]
    fn a_singular_covariance_is_refused() {
        let s = DMatrix::from_row_slice(2, 2, &[1.0, 1.0, 1.0, 1.0]);
        assert_eq!(
            mahalanobis(&[1.0, 2.0], &s).unwrap_err().reason,
            "the covariance matrix is not positive definite"
        );
    }
}
