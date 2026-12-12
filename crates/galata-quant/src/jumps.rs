//! **Jumps in a series of intraday returns** (`port-ten-signals-to-rust`).
//!
//! - [`ratio`]: Huang and Tauchen's (2005) relative jump over one window,
//!   RJ = (RV − BV)/RV, and its ratio statistic
//!   z = RJ / √(θ M⁻¹ max(1, TQ/BV²)), θ = (π/2)² + π − 5, one-sided N(0, 1)
//!   under no jump, with the small-sample factors M/(M − 1) on the bipower
//!   variation and M/(M − 2) on the tripower quarticity.
//! - [`periodicity`]: Boudt, Croux and Laurent's (2011) robust factor per
//!   slot of the day, so the day's shape is not mistaken for jumps.
//! - [`lee_mykland`]: Lee and Mykland's (2008) test of each return against a
//!   local bipower scale made only of the returns before it.
//! - [`intensity`]: Σ exp(−Δt/τ) over past jumps, a Hawkes intensity with
//!   fixed parameters.
//!
//! The oracle is galata-research's `gr.jumps` and galata-datawatch's
//! `py/signals/jumps.py`, on `testdata/signals/jumps.json`.
//!
//! **A series is one instrument's rows in time order**, and a row may hold no
//! return (`None`). The previous row is the row before, whatever time lies
//! between them: a caller that has dropped the rows without a return pairs
//! each return with the last one there was.
//!
//! **A factor that is not a number judges as a jump.** A slot with a single
//! return in the fit has no ShortH scale; the oracle's arithmetic then makes
//! every factor of that instrument NaN, each L NaN, and each such return a
//! jump (its comparison orders NaN above every number). That is ported as it
//! is, and the caller sees it: `l` is NaN.

use std::f64::consts::PI;

use crate::Refused;

const DAY: i64 = 86_400_000_000;
const MINUTE: i64 = 60_000_000;
/// Boudt, Croux and Laurent's weights keep z² ≤ χ²₁(0.99)...
const CHI2_99: f64 = 6.635;
/// ...and correct the truncated variance back to one.
const WSD_CONSISTENCY: f64 = 1.081;
const SHORTH_CONSISTENCY: f64 = 0.741;

/// What [`ratio`] finds in one window of returns.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ratio {
    /// Realized variance, Σr².
    pub rv: f64,
    /// Bipower variation.
    pub bv: f64,
    /// Tripower quarticity.
    pub tq: f64,
    /// The relative jump, (RV − BV)/RV.
    pub rj: f64,
    /// The jump share, max(RJ, 0).
    pub share: f64,
    /// The ratio statistic.
    pub z: f64,
}

/// RV, BV, TQ, RJ, the jump share and the ratio statistic over one window.
/// Refused under three returns, and when the window has no variation.
pub fn ratio(returns: &[f64]) -> Result<Ratio, Refused> {
    let m = returns.len();
    if m < 3 {
        return Err(Refused::new(format!(
            "{m} returns cannot make bipower and tripower variation"
        )));
    }
    let theta = (PI / 2.0).powi(2) + PI - 5.0;
    let mu_43 = 2f64.powf(2.0 / 3.0) * libm::tgamma(7.0 / 6.0) / libm::tgamma(0.5);
    let a: Vec<f64> = returns.iter().map(|x| x.abs()).collect();
    let rv: f64 = returns.iter().map(|x| x * x).sum();
    let mf = m as f64;
    let pairs: f64 = (1..m).map(|i| a[i] * a[i - 1]).sum();
    let bv = (PI / 2.0) * (mf / (mf - 1.0)) * pairs;
    let triples: f64 = (2..m)
        .map(|i| (a[i] * a[i - 1] * a[i - 2]).powf(4.0 / 3.0))
        .sum();
    let tq = mf * mu_43.powf(-3.0) * (mf / (mf - 2.0)) * triples;
    if rv <= 0.0 || bv <= 0.0 {
        return Err(Refused::new("no variation in the window"));
    }
    let rj = (rv - bv) / rv;
    let z = rj / (theta / mf * (tq / (bv * bv)).max(1.0)).sqrt();
    Ok(Ratio {
        rv,
        bv,
        tq,
        rj,
        share: rj.max(0.0),
        z,
    })
}

/// Σ exp(−(asof − t)/τ) over the times at or before `asof`.
pub fn intensity(times: &[i64], asof: i64, tau: i64) -> f64 {
    times
        .iter()
        .filter(|t| **t <= asof)
        .map(|t| (-((asof - t) as f64) / tau as f64).exp())
        .sum()
}

/// C_n + S_n·β*, β* = −log(−log(1 − α)): the |L| above which a return is a
/// jump among `n`, by Lee and Mykland's Gumbel limit.
pub fn gumbel_threshold(n: usize, alpha: f64) -> Result<f64, Refused> {
    if n < 3 || !(alpha > 0.0 && alpha < 1.0) {
        return Err(Refused::new(format!(
            "n={n}, alpha={alpha:?}: the Gumbel threshold needs n ≥ 3 and 0 < alpha < 1"
        )));
    }
    let c = (2.0 / PI).sqrt();
    let log_n = (n as f64).ln();
    let root = (2.0 * log_n).sqrt();
    let c_n = root / c - (PI.ln() + log_n.ln()) / (2.0 * c * root);
    let s_n = 1.0 / (c * root);
    Ok(c_n + s_n * -(-(1.0 - alpha).ln()).ln())
}

/// Lee and Mykland's window for `per_day` returns in 24 hours: ⌈√(252·n)⌉,
/// their table's 270 at 5 minutes.
pub fn window(per_day: usize) -> usize {
    ((252 * per_day) as f64).sqrt().ceil() as usize
}

/// One slot's factor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Factor {
    /// The slot of the UTC day, from 0.
    pub slot: u32,
    /// The standardised returns the slot held.
    pub n: usize,
    /// The slot's volatility over the day's, mean f² = 1 over the slots.
    pub factor: f64,
}

/// The slot of the UTC day a bar opening at `ts` is in.
pub fn slot_of(ts: i64, slot_minutes: u32) -> u32 {
    (ts.rem_euclid(DAY) / MINUTE) as u32 / slot_minutes
}

fn shorth(values: &[f64]) -> Option<f64> {
    let mut x = values.to_vec();
    x.sort_by(f64::total_cmp);
    let n = x.len();
    if n < 2 {
        return None;
    }
    let h = n / 2 + 1;
    (0..=n - h)
        .map(|i| x[i + h - 1] - x[i])
        .min_by(f64::total_cmp)
        .map(|width| SHORTH_CONSISTENCY * width)
}

/// Boudt, Croux and Laurent's (2011) robust periodicity of one instrument,
/// by slot of the UTC day, ordered by slot.
///
/// 1. Each return over its UTC day's bipower scale
///    √((π/2) Σ|r_i||r_{i−1}| / (M − 1)). A day with fewer than half of
///    `per_day` returns has no scale.
/// 2. Per slot, the ShortH scale of the standardised returns, normalised to
///    mean f² = 1.
/// 3. Per slot, the weighted standard deviation √(1.081 Σ w r̄² / Σ w), w = 1
///    where (r̄ / f^ShortH)² ≤ 6.635, normalised to mean f² = 1.
///
/// `fit`, when given, keeps the rows whose bar opened at or after its first
/// instant and closed at or before its second. `per_day` is the returns in
/// 24 hours at the bars' width.
pub fn periodicity(
    ts: &[i64],
    close_ts: &[i64],
    returns: &[Option<f64>],
    slot_minutes: u32,
    per_day: f64,
    fit: Option<(i64, i64)>,
) -> Vec<Factor> {
    let rows: Vec<usize> = (0..ts.len())
        .filter(|i| fit.is_none_or(|(lo, hi)| ts[*i] >= lo && close_ts[*i] <= hi))
        .collect();
    // Per day: the returns there, and the sum of their products with the row before.
    let mut days: std::collections::BTreeMap<i64, (usize, f64)> = Default::default();
    let mut before: Option<f64> = None;
    let mut first = true;
    for &i in &rows {
        let day = days.entry(ts[i].div_euclid(DAY)).or_insert((0, 0.0));
        if let Some(r) = returns[i] {
            day.0 += 1;
            if let (false, Some(b)) = (first, before) {
                day.1 += r.abs() * b.abs();
            }
        }
        before = returns[i];
        first = false;
    }
    let mut slots: std::collections::BTreeMap<u32, Vec<f64>> = Default::default();
    for &i in &rows {
        let (m, sum) = days[&ts[i].div_euclid(DAY)];
        if !(m as f64 >= per_day / 2.0 && m > 1 && sum > 0.0) {
            continue;
        }
        let scale = ((PI / 2.0) * sum / (m as f64 - 1.0)).sqrt();
        if let Some(r) = returns[i] {
            slots
                .entry(slot_of(ts[i], slot_minutes))
                .or_default()
                .push(r / scale);
        }
    }
    let mean_square = |values: &[f64]| -> Option<f64> {
        (!values.is_empty())
            .then(|| values.iter().map(|v| v * v).sum::<f64>() / values.len() as f64)
    };
    let scales: Vec<Option<f64>> = slots.values().map(|z| shorth(z)).collect();
    let present: Vec<f64> = scales.iter().flatten().copied().collect();
    let norm = mean_square(&present).map(f64::sqrt);
    let weighted: Vec<f64> = slots
        .values()
        .zip(&scales)
        .map(|(z, scale)| {
            let (mut top, mut bottom) = (0.0, 0.0);
            if let (Some(scale), Some(norm)) = (scale, norm) {
                let f = scale / norm;
                for v in z {
                    let w = if (v / f).powi(2) <= CHI2_99 { 1.0 } else { 0.0 };
                    top += w * v * v;
                    bottom += w;
                }
            }
            (WSD_CONSISTENCY * top / bottom).sqrt()
        })
        .collect();
    let norm = mean_square(&weighted).map(f64::sqrt).unwrap_or(f64::NAN);
    slots
        .iter()
        .zip(&weighted)
        .map(|((slot, z), wsd)| Factor {
            slot: *slot,
            n: z.len(),
            factor: wsd / norm,
        })
        .collect()
}

/// One instrument's returns, judged.
#[derive(Debug, Clone, PartialEq)]
pub struct Judged {
    /// The |L| above which a return is a jump.
    pub threshold: f64,
    /// Each row's local scale; `None` until `window − 2` pairs exist before it.
    pub sigma_local: Vec<Option<f64>>,
    /// Each row's return over its scale.
    pub l: Vec<Option<f64>>,
    /// Whether each row is a jump; a row with no L is not.
    pub jump: Vec<bool>,
}

/// Lee and Mykland's (2008) test of each return, by their Gumbel rule.
///
/// `sigma_local` at a return is the root of the mean of |r_j||r_{j−1}| over
/// the `window − 2` pairs **strictly before** it, and `None` until that many
/// exist: the scale never sees the return it judges. With `factors`, each
/// return is divided by its own first; a row with no factor is not judged. A
/// jump is |L| above [`gumbel_threshold`] for `per_day` returns at `alpha`,
/// which bounds the chance of any false jump in a day.
pub fn lee_mykland(
    returns: &[Option<f64>],
    factors: Option<&[Option<f64>]>,
    window: usize,
    per_day: usize,
    alpha: f64,
) -> Result<Judged, Refused> {
    if window < 3 {
        return Err(Refused::new(format!(
            "window={window}: the bipower scale needs K ≥ 3"
        )));
    }
    let threshold = gumbel_threshold(per_day, alpha)?;
    let n = returns.len();
    let scaled: Vec<Option<f64>> = (0..n)
        .map(|i| match factors {
            Some(f) => returns[i].zip(f[i]).map(|(r, f)| r / f),
            None => returns[i],
        })
        .collect();
    let pair: Vec<Option<f64>> = (0..n)
        .map(|i| {
            if i == 0 {
                return None;
            }
            scaled[i].zip(scaled[i - 1]).map(|(a, b)| a.abs() * b.abs())
        })
        .collect();
    let pairs = window - 2;
    // The pairs in the window ending at row e, when every one is there.
    let whole = |e: usize| -> Option<f64> {
        if e + 1 < pairs {
            return None;
        }
        let span = &pair[e + 1 - pairs..=e];
        span.iter()
            .all(Option::is_some)
            .then(|| span.iter().flatten().sum::<f64>())
    };
    let mut out = Judged {
        threshold,
        sigma_local: Vec::with_capacity(n),
        l: Vec::with_capacity(n),
        jump: Vec::with_capacity(n),
    };
    for (i, r) in scaled.iter().enumerate() {
        let sigma = (i > 0)
            .then(|| whole(i - 1))
            .flatten()
            .map(|sum| (sum / pairs as f64).sqrt());
        let l = r.zip(sigma).map(|(r, s)| r / s);
        out.sigma_local.push(sigma);
        out.l.push(l);
        // NaN orders above every number, as the oracle's comparison has it.
        out.jump
            .push(l.is_some_and(|l| l.is_nan() || l.abs() > threshold));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_table_of_lee_and_mykland() {
        assert_eq!(window(288), 270);
        assert_eq!(window(96), 156);
        assert_eq!(window(24), 78);
    }

    #[test]
    fn two_returns_make_no_bipower() {
        assert_eq!(
            ratio(&[0.1, 0.2]).unwrap_err().reason,
            "2 returns cannot make bipower and tripower variation"
        );
        assert_eq!(
            ratio(&[0.0; 20]).unwrap_err().reason,
            "no variation in the window"
        );
    }

    #[test]
    fn a_scale_never_sees_the_return_it_judges() {
        // Window 5: three pairs strictly before the return judged.
        let r: Vec<Option<f64>> = [1.0, 1.0, 1.0, 1.0, 1.0, 50.0, 1.0]
            .iter()
            .map(|v| Some(*v))
            .collect();
        let out = lee_mykland(&r, None, 5, 288, 0.01).unwrap();
        assert_eq!(out.sigma_local[..4], [None, None, None, None]);
        assert_eq!(out.sigma_local[4], Some(1.0));
        // The 50 is judged against a scale of ones.
        assert_eq!(out.l[5], Some(50.0));
        assert!(out.jump[5]);
        assert!(!out.jump[4]);
    }

    #[test]
    fn a_slot_is_a_piece_of_the_utc_day() {
        assert_eq!(slot_of(0, 60), 0);
        assert_eq!(slot_of(23 * 60 * MINUTE + 59 * MINUTE, 60), 23);
        assert_eq!(slot_of(DAY + 5 * MINUTE, 5), 1);
    }

    #[test]
    fn only_past_jumps_count() {
        assert_eq!(intensity(&[10, 20], 10, 5), 1.0);
        assert_eq!(intensity(&[], 10, 5), 0.0);
    }
}
