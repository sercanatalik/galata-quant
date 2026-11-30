//! **Parametric value at risk, and each exposure's share of it.**
//!
//! Delta-normal VaR over a covariance of returns and exposures in money:
//!
//! - VaR = z·√(wᵀΣw), z the standard normal quantile at the confidence;
//! - marginal VaRᵢ = z·(Σw)ᵢ/√(wᵀΣw), the VaR added per extra unit of
//!   exposure i;
//! - component VaRᵢ = wᵢ·marginalᵢ, negative when exposure i hedges the rest.
//!   By Euler's theorem the components sum to VaR.
//!
//! As galata-desk's `risk/var.rs` computed them, which this replaces
//! (`add-risk-controls`, design D4). Σ is not inverted, so a singular Σ —
//! two instruments that move as one — is a figure, not a refusal; a Σ whose
//! quadratic form is negative or not finite is refused.

use nalgebra::{DMatrix, DVector};
use statrs::distribution::{ContinuousCDF, Normal};

use crate::Refused;

/// The standard normal quantile at 99%, as the desk stated it.
pub const Z99: f64 = 2.326_347_874_040_841;

/// The standard normal quantile at a confidence in (0.5, 1).
pub fn z(confidence: f64) -> Result<f64, Refused> {
    if !(confidence > 0.5 && confidence < 1.0) {
        return Err(Refused::new(format!(
            "confidence={confidence} must be inside (0.5, 1)"
        )));
    }
    let normal = Normal::new(0.0, 1.0).expect("the standard normal");
    Ok(normal.inverse_cdf(confidence))
}

fn quad(sigma: &DMatrix<f64>, w: &[f64]) -> Result<(f64, DVector<f64>), Refused> {
    if sigma.nrows() != sigma.ncols() || sigma.nrows() != w.len() {
        return Err(Refused::new(format!(
            "a {}×{} covariance cannot weigh {} exposures",
            sigma.nrows(),
            sigma.ncols(),
            w.len()
        )));
    }
    let w = DVector::from_column_slice(w);
    let sw = sigma * &w;
    let q = w.dot(&sw);
    // A positive semi-definite Σ gives q ≥ 0; rounding can leave it a hair
    // under zero, which is zero. Anything further under is not a covariance.
    let scale =
        w.iter().map(|x| x * x).sum::<f64>() * sigma.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    if !q.is_finite() || q < -1e-12 * scale.max(f64::MIN_POSITIVE) {
        return Err(Refused::new(format!(
            "the covariance gives the exposures a variance of {q:e}: it is not a covariance"
        )));
    }
    Ok((q.max(0.0), sw))
}

/// Parametric VaR: z·√(wᵀΣw), in the exposures' unit.
pub fn parametric(sigma: &DMatrix<f64>, w: &[f64], z: f64) -> Result<f64, Refused> {
    let (q, _) = quad(sigma, w)?;
    Ok(z * q.sqrt())
}

/// One exposure's share of parametric VaR.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Component {
    /// VaR added per extra unit of the exposure.
    pub marginal: f64,
    /// The exposure times its marginal; negative when it hedges.
    pub component: f64,
}

/// Each exposure's marginal and component VaR, in `w`'s order. A book with
/// no variance has none to share: every marginal and component is zero.
pub fn components(sigma: &DMatrix<f64>, w: &[f64], z: f64) -> Result<Vec<Component>, Refused> {
    let (q, sw) = quad(sigma, w)?;
    let sp = q.sqrt();
    Ok(w.iter()
        .zip(sw.iter())
        .map(|(wi, s)| {
            let marginal = if sp > 0.0 { z * s / sp } else { 0.0 };
            Component {
                marginal,
                component: wi * marginal,
            }
        })
        .collect())
}

/// One group of exposures' VaR (`add-strategy-risk`): a strategy's, say.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Grouped {
    /// Its VaR as if it were the whole book: z·√(gᵀΣg).
    pub alone: f64,
    /// Its component of the book's VaR: z·(gᵀΣw)/√(wᵀΣw); negative when it
    /// hedges the rest. The groups' shares sum to the book's VaR when the
    /// groups sum to the book.
    pub share: f64,
}

/// **Each group's VaR alone and its share of the book's**, under one
/// covariance: `total` is the book's exposures and each group a part of it,
/// all in the same factor order. Refused where [`parametric`] would be, for
/// the book or for a group. A book with no variance has none to share: every
/// share is zero.
pub fn grouped(
    sigma: &DMatrix<f64>,
    total: &[f64],
    groups: &[Vec<f64>],
    z: f64,
) -> Result<Vec<Grouped>, Refused> {
    let (q, sw) = quad(sigma, total)?;
    let sp = q.sqrt();
    groups
        .iter()
        .map(|g| {
            let (qg, _) = quad(sigma, g)?;
            let g = DVector::from_column_slice(g);
            Ok(Grouped {
                alone: z * qg.sqrt(),
                share: if sp > 0.0 { z * g.dot(&sw) / sp } else { 0.0 },
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// galata-desk's test covariance: vols 2%, 3%, 1%; correlations 0.8, 0.2, 0.1.
    fn cov3() -> DMatrix<f64> {
        let v = [0.02, 0.03, 0.01];
        let rho = [[1.0, 0.8, 0.2], [0.8, 1.0, 0.1], [0.2, 0.1, 1.0]];
        DMatrix::from_fn(3, 3, |i, j| rho[i][j] * v[i] * v[j])
    }

    #[test]
    fn z99_is_the_normal_quantile() {
        assert!((z(0.99).unwrap() - Z99).abs() < 1e-12);
        assert!(z(1.0).is_err());
    }

    #[test]
    fn the_desks_book_against_numpy() {
        // numpy: z*sqrt(w@S@w) and w*z*(S@w)/sqrt(w@S@w), computed independently
        // (crates/galata-quant/tests/var_oracle.py).
        let w = [10_000.0, 5_000.0, -3_000.0];
        let var = parametric(&cov3(), &w, Z99).unwrap();
        let close = |ours: f64, theirs: f64| ((ours - theirs) / theirs).abs() < 1e-10;
        assert!(close(var, 764.869784994135), "{var}");
        let c = components(&cov3(), &w, Z99).unwrap();
        for (ours, theirs) in
            c.iter()
                .zip([444.34618406689805, 325.8302830617939, -5.306682134556905])
        {
            assert!(
                close(ours.component, theirs),
                "{} against {theirs}",
                ours.component
            );
        }
        let sum: f64 = c.iter().map(|x| x.component).sum();
        assert!(
            ((sum - var) / var).abs() < 1e-9,
            "the components sum to VaR"
        );
    }

    #[test]
    fn a_hedging_short_has_a_negative_component() {
        let c = components(&cov3(), &[10_000.0, -4_000.0, 0.0], Z99).unwrap();
        assert!(c[1].component < 0.0 && c[0].component > 0.0, "{c:?}");
    }

    #[test]
    fn a_singular_covariance_is_a_figure_and_a_negative_one_is_refused() {
        let same = DMatrix::from_row_slice(2, 2, &[1e-4, 1e-4, 1e-4, 1e-4]);
        assert!(
            parametric(&same, &[1_000.0, -1_000.0], Z99).unwrap().abs() < 1e-9,
            "a perfect hedge has no VaR"
        );
        let bad = DMatrix::from_row_slice(2, 2, &[1e-4, 2e-4, 2e-4, 1e-4]);
        assert!(
            parametric(&bad, &[1_000.0, -1_000.0], Z99)
                .unwrap_err()
                .reason
                .contains("not a covariance")
        );
        assert!(
            parametric(&same, &[1.0], Z99)
                .unwrap_err()
                .reason
                .contains("cannot weigh")
        );
    }

    #[test]
    fn two_strategies_on_one_factor() {
        // BTC alone at a 2% daily volatility: the book +40,000, `trend`
        // +60,000, `carry` -20,000.
        let sigma = DMatrix::from_element(1, 1, 0.02 * 0.02);
        let book = parametric(&sigma, &[40_000.0], Z99).unwrap();
        let g = grouped(&sigma, &[40_000.0], &[vec![60_000.0], vec![-20_000.0]], Z99).unwrap();
        let near = |a: f64, b: f64| (a - b).abs() < 1e-9 * b.abs().max(1.0);
        assert!(near(g[0].alone, 1.5 * book) && near(g[1].alone, 0.5 * book));
        assert!(near(g[0].share, 1.5 * book) && near(g[1].share, -0.5 * book));
    }

    #[test]
    fn the_shares_sum_to_the_books_var_and_one_factor_groups_are_components() {
        let sigma = cov3();
        let mut state = 7u64;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 33) % 20_001) as f64 - 10_000.0
        };
        for _ in 0..200 {
            let parts: Vec<Vec<f64>> = (0..4).map(|_| vec![next(), next(), next()]).collect();
            let total: Vec<f64> = (0..3).map(|i| parts.iter().map(|p| p[i]).sum()).collect();
            let book = parametric(&sigma, &total, Z99).unwrap();
            let sum: f64 = grouped(&sigma, &total, &parts, Z99)
                .unwrap()
                .iter()
                .map(|g| g.share)
                .sum();
            assert!(
                (sum - book).abs() <= 1e-9 * book.max(1.0),
                "{sum} != {book}"
            );
        }
        let w = [1_000.0, -500.0, 2_000.0];
        let unit = |i: usize| {
            let mut g = vec![0.0; 3];
            g[i] = w[i];
            g
        };
        let g = grouped(&sigma, &w, &[unit(0), unit(1), unit(2)], Z99).unwrap();
        let c = components(&sigma, &w, Z99).unwrap();
        for i in 0..3 {
            assert!((g[i].share - c[i].component).abs() < 1e-9);
        }
    }

    #[test]
    fn grouped_is_refused_where_parametric_is() {
        let bad = DMatrix::from_element(1, 1, -1.0);
        assert!(grouped(&bad, &[1.0], &[vec![1.0]], Z99).is_err());
        assert!(grouped(&cov3(), &[1.0, 2.0], &[vec![1.0, 2.0]], Z99).is_err());
        // No variance: no share.
        let zero = DMatrix::zeros(1, 1);
        assert_eq!(
            grouped(&zero, &[0.0], &[vec![0.0]], Z99).unwrap()[0].share,
            0.0
        );
    }
}
