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
//!
//! And one thing that is not read from a Σ (`port-realvol-to-rust`):
//!
//! - **Least squares**, by Householder QR with column pivoting (Golub and
//!   Van Loan, *Matrix Computations*, §5.4.2): the β minimising ‖Xβ − y‖ for a
//!   design of full column rank. A design that is not is refused: a
//!   minimum-norm answer is one nobody chose. Its condition number is there
//!   to be measured, with the columns' units taken out: two solvers agree on
//!   a fitted value to about that number times machine precision.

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

/// The β minimising ‖Xβ − y‖₂, for a design of full column rank.
///
/// Householder QR with column pivoting. Column k of the reduced design is
/// taken as dependent on those before it when its remaining norm is at or
/// under max(rows, columns)·ε times the largest column's: the design then
/// has rank k and is refused. So is one with fewer rows than columns, and a
/// value that is not finite.
pub fn least_squares(x: &DMatrix<f64>, y: &[f64]) -> Result<Vec<f64>, Refused> {
    let (m, n) = (x.nrows(), x.ncols());
    if y.len() != m {
        return Err(Refused::new(format!(
            "the design has {m} rows and the target {}",
            y.len()
        )));
    }
    if n == 0 || m < n {
        return Err(Refused::new(format!(
            "{m} rows cannot fit {n} coefficients"
        )));
    }
    if x.iter().chain(y.iter()).any(|v| !v.is_finite()) {
        return Err(Refused::new(
            "the design or the target holds a value that is not finite",
        ));
    }
    let mut a: Vec<Vec<f64>> = (0..n)
        .map(|j| x.column(j).iter().copied().collect())
        .collect();
    let mut b = y.to_vec();
    let mut perm: Vec<usize> = (0..n).collect();
    let tolerance = m.max(n) as f64 * f64::EPSILON;
    let mut largest = 0.0;
    for k in 0..n {
        // The remaining column with the largest norm below row k comes next.
        let norm = |c: &Vec<f64>| c[k..].iter().map(|v| v * v).sum::<f64>().sqrt();
        let (p, len) = (k..n)
            .map(|j| (j, norm(&a[j])))
            .fold((k, -1.0), |best, c| if c.1 > best.1 { c } else { best });
        if k == 0 {
            largest = len;
        }
        if len <= tolerance * largest {
            return Err(Refused::new(format!(
                "the design has rank {k}, under its {n} columns"
            )));
        }
        a.swap(k, p);
        perm.swap(k, p);
        // The reflection that takes column k's tail to (alpha, 0, …, 0).
        let alpha = if a[k][k] > 0.0 { -len } else { len };
        let mut v = a[k][k..].to_vec();
        v[0] -= alpha;
        let vv: f64 = v.iter().map(|t| t * t).sum();
        let reflect = |c: &mut [f64]| {
            let dot: f64 = v.iter().zip(c[k..].iter()).map(|(p, q)| p * q).sum();
            let f = 2.0 * dot / vv;
            for (q, p) in c[k..].iter_mut().zip(v.iter()) {
                *q -= f * p;
            }
        };
        for column in a.iter_mut().skip(k + 1) {
            reflect(column);
        }
        reflect(&mut b);
        a[k][k] = alpha;
        for below in a[k][k + 1..].iter_mut() {
            *below = 0.0;
        }
    }
    // R z = (Qᵀy)'s first n entries, from the last row up; β is z unpermuted.
    let mut z = vec![0.0; n];
    for k in (0..n).rev() {
        let known: f64 = (k + 1..n).map(|j| a[j][k] * z[j]).sum();
        z[k] = (b[k] - known) / a[k][k];
    }
    let mut beta = vec![0.0; n];
    for (k, column) in perm.iter().enumerate() {
        beta[*column] = z[k];
    }
    Ok(beta)
}

/// A design's 2-norm condition number with each column scaled to unit
/// length: what is left of `condition` when the columns' units are taken
/// out. An intercept of 1 beside a regressor near 1e-4 gives a large
/// `condition` and says nothing about how well the fit is determined; this
/// is within √columns of the least any column scaling reaches (van der Sluis
/// 1969), and is the number two solvers' agreement on a fitted value is
/// measured against. Infinite with a column of zeros.
pub fn condition_scaled(x: &DMatrix<f64>) -> f64 {
    let mut scaled = x.clone();
    for mut column in scaled.column_iter_mut() {
        let length = column.norm();
        if length == 0.0 || !length.is_finite() {
            return f64::INFINITY;
        }
        column /= length;
    }
    condition(&scaled)
}

/// A design's 2-norm condition number: its largest singular value over its
/// smallest. Infinite for a design without full column rank.
pub fn condition(x: &DMatrix<f64>) -> f64 {
    let s = x.clone().svd(false, false).singular_values;
    let (hi, lo) = s.iter().fold((0.0f64, f64::INFINITY), |(hi, lo), v| {
        (hi.max(*v), lo.min(*v))
    });
    if lo > 0.0 { hi / lo } else { f64::INFINITY }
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
    #[test]
    fn least_squares_recovers_a_known_solution() {
        // y = 2 − 3a + 0.5b exactly, on six rows.
        let rows: [(f64, f64); 6] = [
            (1.0, 2.0),
            (2.0, -1.0),
            (3.0, 4.0),
            (-1.0, 0.5),
            (0.0, 7.0),
            (5.0, 5.0),
        ];
        let x = DMatrix::from_fn(6, 3, |i, j| [1.0, rows[i].0, rows[i].1][j]);
        let y: Vec<f64> = rows.iter().map(|(a, b)| 2.0 - 3.0 * a + 0.5 * b).collect();
        let beta = least_squares(&x, &y).unwrap();
        for (got, want) in beta.iter().zip([2.0, -3.0, 0.5]) {
            assert!((got - want).abs() < 1e-13, "{got} against {want}");
        }
    }

    #[test]
    fn least_squares_leaves_a_residual_orthogonal_to_the_design() {
        // Five near-collinear columns, as a day's RV beside its own means.
        let m = 120;
        let base: Vec<f64> = (0..m)
            .map(|i| 1e-4 * (1.0 + (i as f64 * 0.37).sin().abs()))
            .collect();
        let mean = |i: usize, w: usize| {
            base[i.saturating_sub(w - 1)..=i].iter().sum::<f64>() / (i.min(w - 1) + 1) as f64
        };
        let x = DMatrix::from_fn(m, 5, |i, j| match j {
            0 => 1.0,
            1 => base[i],
            2 => base[i] * (1.0 + 1e-3 * (i as f64).cos()),
            3 => mean(i, 7),
            _ => mean(i, 30),
        });
        let y: Vec<f64> = (0..m)
            .map(|i| base[(i + 1) % m] + 1e-6 * (i as f64 * 1.3).sin())
            .collect();
        let beta = least_squares(&x, &y).unwrap();
        let fitted = &x * DVector::from_column_slice(&beta);
        let residual = DVector::from_column_slice(&y) - fitted;
        // Xᵀ(y − Xβ) = 0 at the minimum, to rounding against each column's scale.
        for j in 0..5 {
            let column = x.column(j);
            let slack = column.norm() * DVector::from_column_slice(&y).norm() * 1e-12;
            assert!(column.dot(&residual).abs() <= slack, "column {j}");
        }
        // Mostly its columns' units: an intercept of 1 beside values near 1e-4.
        assert!(
            condition(&x) > 1e4,
            "the design is meant to be ill-conditioned"
        );
        assert!(condition_scaled(&x) < condition(&x) / 10.0);
    }

    #[test]
    fn a_rank_deficient_design_is_refused() {
        // The third column is the sum of the first two.
        let x = DMatrix::from_fn(8, 3, |i, j| {
            let (a, b) = (i as f64, (i * i) as f64);
            [a, b, a + b][j]
        });
        let e = least_squares(&x, &[1.0; 8]).unwrap_err();
        assert_eq!(e.reason, "the design has rank 2, under its 3 columns");
        assert!(condition(&x) > 1e12);
    }

    #[test]
    fn least_squares_refuses_what_it_cannot_fit() {
        let x = DMatrix::from_row_slice(2, 3, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!(
            least_squares(&x, &[1.0, 2.0]).unwrap_err().reason,
            "2 rows cannot fit 3 coefficients"
        );
        let x = DMatrix::from_row_slice(3, 1, &[1.0, f64::NAN, 3.0]);
        assert_eq!(
            least_squares(&x, &[1.0, 2.0, 3.0]).unwrap_err().reason,
            "the design or the target holds a value that is not finite"
        );
        let x = DMatrix::from_row_slice(3, 1, &[1.0, 2.0, 3.0]);
        assert_eq!(
            least_squares(&x, &[1.0, 2.0]).unwrap_err().reason,
            "the design has 3 rows and the target 2"
        );
    }

    #[test]
    fn the_identity_is_perfectly_conditioned() {
        assert_eq!(condition(&DMatrix::<f64>::identity(3, 3)), 1.0);
        // Units alone: scaling a column changes one number and not the other.
        let x = DMatrix::from_row_slice(3, 2, &[1.0, 0.0, 0.0, 1e-6, 0.0, 0.0]);
        assert!((condition(&x) - 1e6).abs() < 1e-3);
        assert!((condition_scaled(&x) - 1.0).abs() < 1e-12);
        assert_eq!(
            condition_scaled(&DMatrix::<f64>::zeros(3, 2)),
            f64::INFINITY
        );
    }
}
