//! **RiskMetrics' EWMA covariance**: Σ(t+1) = λΣ(t) + (1 − λ)r(t)r(t)ᵀ over the
//! joint sample, with zero mean. Nothing is estimated.
//!
//! galata-research's `gr.models.corr.ewma`, exactly:
//!
//! - seeded at row w − 1 with the second moment of the first w returns,
//!   yᵀy / w, where the warm-up w defaults to ⌈(1 + λ)/(1 − λ)⌉ — the
//!   effective sample at λ, 33 at 0.94;
//! - the row at close t includes r(t), and is the forecast for t + 1;
//! - no row before the warm-up is returned.
//!
//! Research runs the recursion as one linear filter over the N×N slices; here
//! it is a loop over rows. The arithmetic per element is the same, in the
//! same order — (1 − λ)·(rᵢrⱼ), added to λ·Σᵢⱼ — so the two agree to rounding.

use nalgebra::DMatrix;

use crate::Refused;
use crate::joint::Joint;

/// An EWMA fit: one Σ per kept row of the joint sample.
#[derive(Debug, Clone, PartialEq)]
pub struct EwmaFit {
    /// The instruments, the matrices' order.
    pub tickers: Vec<String>,
    /// The decay.
    pub lam: f64,
    /// The rows that seeded the recursion.
    pub warmup: usize,
    /// The joint sample's length.
    pub nobs: usize,
    /// Each returned row's bar opening: the joint sample's from row w − 1 on.
    pub ts: Vec<i64>,
    /// Each returned row's bar close.
    pub close_ts: Vec<i64>,
    /// Each returned row's `after_gap`.
    pub after_gap: Vec<bool>,
    /// Σ after each returned row.
    pub sigma: Vec<DMatrix<f64>>,
}

/// The default warm-up at λ: ⌈(1 + λ)/(1 − λ)⌉, refused outside (0, 1).
pub fn warmup(lam: f64, warmup: Option<usize>) -> Result<usize, Refused> {
    if !(lam > 0.0 && lam < 1.0) {
        return Err(Refused::new(format!("lam={lam} must be inside (0, 1)")));
    }
    match warmup {
        Some(0) => Err(Refused::new("warmup must be at least 1")),
        Some(w) => Ok(w),
        None => Ok(((1.0 + lam) / (1.0 - lam)).ceil() as usize),
    }
}

/// The effective sample of an EWMA at λ over n observations; `None` is
/// infinitely many: (1 + λ)/(1 − λ). Refused outside [0, 1).
pub fn n_eff(lam: f64, n: Option<f64>) -> Result<f64, Refused> {
    if !(0.0..1.0).contains(&lam) {
        return Err(Refused::new(format!("lam={lam} must be in [0, 1)")));
    }
    Ok(match n {
        None => (1.0 + lam) / (1.0 - lam),
        Some(n) if n.is_infinite() => (1.0 + lam) / (1.0 - lam),
        Some(n) => {
            let (ln, l2n) = (lam.powf(n), lam.powf(2.0 * n));
            (1.0 - ln).powi(2) * (1.0 + lam) / ((1.0 - lam) * (1.0 - l2n))
        }
    })
}

/// The EWMA covariance over a joint sample.
///
/// Refused when λ is outside (0, 1), or when the sample is shorter than the
/// warm-up, naming the instrument whose first return starts it.
pub fn ewma(joint: &Joint, lam: f64, warmup_rows: Option<usize>) -> Result<EwmaFit, Refused> {
    let (w, sigma) = ewma_path(
        &joint.values,
        joint.rows(),
        joint.width(),
        &joint.youngest,
        lam,
        warmup_rows,
    )?;
    Ok(EwmaFit {
        tickers: joint.tickers.clone(),
        lam,
        warmup: w,
        nobs: joint.rows(),
        ts: joint.ts[w - 1..].to_vec(),
        close_ts: joint.close_ts[w - 1..].to_vec(),
        after_gap: joint.after_gap[w - 1..].to_vec(),
        sigma,
    })
}

/// The recursion itself, over a row-major (rows × width) joint sample whose
/// first return is `youngest`'s: the warm-up used and Σ after each row from
/// w − 1 on. [`ewma`] is this with the joint sample's rows attached.
pub fn ewma_path(
    values: &[f64],
    t: usize,
    n: usize,
    youngest: &str,
    lam: f64,
    warmup_rows: Option<usize>,
) -> Result<(usize, Vec<DMatrix<f64>>), Refused> {
    let w = warmup(lam, warmup_rows)?;
    if values.len() != t * n {
        return Err(Refused::new(format!(
            "{} values are not {t} rows of {n}",
            values.len()
        )));
    }
    if t < w {
        return Err(Refused::new(format!(
            "the joint sample holds {t} returns, under warmup={w}: it starts at {youngest}'s first return"
        )));
    }
    let row = |r: usize| &values[r * n..(r + 1) * n];
    // The seed: yᵀy / w over the first w rows.
    let mut s = DMatrix::<f64>::zeros(n, n);
    for r in 0..w {
        let y = row(r);
        for i in 0..n {
            for j in 0..n {
                s[(i, j)] += y[i] * y[j];
            }
        }
    }
    s /= w as f64;
    let mut sigma = Vec::with_capacity(t - w + 1);
    sigma.push(s.clone());
    let decay = 1.0 - lam;
    for r in w..t {
        let y = row(r);
        for i in 0..n {
            for j in 0..n {
                s[(i, j)] = decay * (y[i] * y[j]) + lam * s[(i, j)];
            }
        }
        sigma.push(s.clone());
    }
    Ok((w, sigma))
}

/// ρ: Σ normalised by its diagonal, Σᵢⱼ / √(ΣᵢᵢΣⱼⱼ).
pub fn correlation(sigma: &DMatrix<f64>) -> DMatrix<f64> {
    let d: Vec<f64> = (0..sigma.nrows()).map(|i| sigma[(i, i)].sqrt()).collect();
    DMatrix::from_fn(sigma.nrows(), sigma.ncols(), |i, j| {
        sigma[(i, j)] / (d[i] * d[j])
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::joint::joint;

    fn sample(rows: usize) -> Joint {
        let mut t = Vec::new();
        let mut ts = Vec::new();
        let mut v = Vec::new();
        for r in 0..rows {
            for (k, name) in ["A", "B"].iter().enumerate() {
                t.push(name.to_string());
                ts.push(r as i64);
                v.push(Some(((r * 7 + k * 3) % 11) as f64 / 100.0 - 0.05));
            }
        }
        let c: Vec<i64> = ts.iter().map(|x| x + 1).collect();
        joint(&t, &ts, &c, &v).unwrap()
    }

    #[test]
    fn the_default_warm_up_at_094_is_33_and_the_first_row_is_the_33rd() {
        assert_eq!(warmup(0.94, None).unwrap(), 33);
        let j = sample(40);
        let fit = ewma(&j, 0.94, None).unwrap();
        assert_eq!(fit.warmup, 33);
        assert_eq!(fit.ts[0], j.ts[32]);
        assert_eq!(fit.sigma.len(), 40 - 33 + 1);
    }

    #[test]
    fn too_few_returns_are_refused_naming_the_count_the_warm_up_and_the_youngest() {
        let e = ewma(&sample(20), 0.94, None).unwrap_err();
        assert_eq!(
            e.reason,
            "the joint sample holds 20 returns, under warmup=33: it starts at B's first return"
        );
    }

    #[test]
    fn the_seed_is_the_second_moment_and_each_row_includes_its_return() {
        let j = sample(5);
        let fit = ewma(&j, 0.5, Some(2)).unwrap();
        let (a0, b0, a1, b1) = (j.row(0)[0], j.row(0)[1], j.row(1)[0], j.row(1)[1]);
        assert_eq!(fit.sigma[0][(0, 1)], (a0 * b0 + a1 * b1) / 2.0);
        let (a2, b2) = (j.row(2)[0], j.row(2)[1]);
        assert_eq!(
            fit.sigma[1][(0, 1)],
            0.5 * (a2 * b2) + 0.5 * fit.sigma[0][(0, 1)]
        );
    }

    #[test]
    fn lam_outside_the_unit_interval_is_refused() {
        assert!(ewma(&sample(40), 1.0, None).is_err());
        assert!(n_eff(1.0, None).is_err());
        assert_eq!(n_eff(0.94, None).unwrap(), 1.94 / (1.0 - 0.94));
    }
}
