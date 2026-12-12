//! **Who moves first**: the shifted Hayashi–Yoshida correlation of two
//! asynchronously quoted prices (`port-ten-signals-to-rust`).
//!
//! Resampling two tick series to a grid pulls their correlation toward zero
//! and loses the milliseconds a lead lives in. Hayashi and Yoshida (2005) sum
//! the products of price changes over every pair of intervals that overlap,
//! on each series' own clock. Hoffmann, Rosenbaum and Yoshida (2013) shift
//! one clock by θ and take the θ that maximises |ρ| as the lead. Huth and
//! Abergel (2014) summarise the lag grid by LLR = Σ_{θ>0} ρ² / Σ_{θ<0} ρ².
//!
//! **Sign.** y's clock is shifted by θ, so if y copies x with a delay d, ρ
//! peaks at θ = d > 0: a positive lead, or an LLR above 1, means **x leads
//! y**.
//!
//! The oracle is galata-research's `gr.leadlag`, on
//! `testdata/signals/leadlag.json`. Times are microseconds; a lag is in
//! milliseconds.

use crate::Refused;

/// One series' distinct times, ascending, and the log of the last price at
/// each: rows sharing a time collapse to the last of them as given.
#[derive(Debug, Clone, PartialEq)]
pub struct Ticks {
    /// The distinct times, ascending.
    pub t: Vec<i64>,
    /// The log price at each.
    pub p: Vec<f64>,
}

/// The ticks of one series. `name` is the side's name in a refusal ("x",
/// "y"). Refused with fewer than two distinct times: a price change needs
/// two.
pub fn ticks(ts: &[i64], price: &[f64], name: &str) -> Result<Ticks, Refused> {
    let mut order: Vec<usize> = (0..ts.len()).collect();
    order.sort_by_key(|i| ts[*i]);
    let mut out = Ticks {
        t: Vec::new(),
        p: Vec::new(),
    };
    for i in order {
        let p = price[i].ln();
        match out.t.last() {
            Some(last) if *last == ts[i] => *out.p.last_mut().expect("as long as t") = p,
            _ => {
                out.t.push(ts[i]);
                out.p.push(p);
            }
        }
    }
    if out.t.len() < 2 {
        return Err(Refused::new(format!(
            "{name} has {} distinct timestamp(s); a price change needs two",
            out.t.len()
        )));
    }
    Ok(out)
}

/// Σ_j Δy_j · Σ_{k overlaps J_j − shift} Δx_k, the inner sum telescoped to
/// x[k₂] − x[k₁ − 1]. An x interval (t_{k−1}, t_k] overlaps (a, b] iff
/// t_k > a and t_{k−1} < b.
fn hy(x: &Ticks, y: &Ticks, shift: i64) -> f64 {
    let n = x.t.len() - 1;
    let mut sum = 0.0;
    for j in 0..y.t.len() - 1 {
        let (a, b) = (y.t[j] - shift, y.t[j + 1] - shift);
        let k1 = x.t.partition_point(|t| *t <= a).clamp(1, n);
        let k2 = x.t.partition_point(|t| *t < b).clamp(1, n);
        if k1 <= k2 && a < x.t[n] && b > x.t[0] {
            sum += (x.p[k2] - x.p[k1 - 1]) * (y.p[j + 1] - y.p[j]);
        }
    }
    sum
}

/// The curve at one lag.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Point {
    /// The shift of y's clock, in milliseconds.
    pub lag_ms: f64,
    /// The shifted Hayashi–Yoshida covariation.
    pub hy: f64,
    /// It over the root of the two realized variances; `None` when either
    /// price never moved.
    pub rho: Option<f64>,
}

/// The shifted correlation at each lag, in the lags' order.
pub fn curve(x: &Ticks, y: &Ticks, lags_ms: &[i64]) -> Vec<Point> {
    let squares = |p: &[f64]| -> f64 { p.windows(2).map(|w| (w[1] - w[0]).powi(2)).sum() };
    let scale = (squares(&x.p) * squares(&y.p)).powf(0.5);
    lags_ms
        .iter()
        .map(|lag| {
            let found = hy(x, y, lag * 1000);
            Point {
                lag_ms: *lag as f64,
                hy: found,
                rho: (scale != 0.0).then(|| found / scale),
            }
        })
        .collect()
}

/// A curve's summary.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Summary {
    /// The lag that maximises |ρ|, the first of equals in the curve's order.
    pub lead_ms: Option<f64>,
    /// ρ there.
    pub rho_lead: Option<f64>,
    /// ρ at no shift.
    pub rho_0: Option<f64>,
    /// Σ_{lag>0} ρ² / Σ_{lag<0} ρ²; `None` when the denominator is zero.
    pub llr: Option<f64>,
}

/// The lead, the correlation there and at zero, and the lead-lag ratio.
pub fn summary(curve: &[Point]) -> Summary {
    let mut best: Option<(f64, f64)> = None;
    for point in curve {
        let Some(rho) = point.rho else { continue };
        // NaN orders above every number, and the first of equals stays.
        let beats = best.is_none_or(|(_, held)| {
            held.abs().total_cmp(&rho.abs()) == std::cmp::Ordering::Less && !held.is_nan()
        });
        if beats {
            best = Some((point.lag_ms, rho));
        }
    }
    let side = |keep: fn(f64) -> bool| -> f64 {
        curve
            .iter()
            .filter(|p| keep(p.lag_ms))
            .filter_map(|p| p.rho)
            .map(|rho| rho * rho)
            .sum()
    };
    let (ahead, behind) = (side(|lag| lag > 0.0), side(|lag| lag < 0.0));
    Summary {
        lead_ms: best.map(|(lag, _)| lag),
        rho_lead: best.map(|(_, rho)| rho),
        rho_0: curve.iter().find(|p| p.lag_ms == 0.0).and_then(|p| p.rho),
        llr: (behind != 0.0).then(|| ahead / behind),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ties_collapse_to_the_last_given() {
        let found = ticks(&[3, 1, 3, 2], &[1.0, 2.0, 4.0, 3.0], "x").unwrap();
        assert_eq!(found.t, vec![1, 2, 3]);
        assert_eq!(found.p, vec![2f64.ln(), 3f64.ln(), 4f64.ln()]);
    }

    #[test]
    fn one_time_is_no_price_change() {
        assert_eq!(
            ticks(&[5, 5], &[1.0, 2.0], "y").unwrap_err().reason,
            "y has 1 distinct timestamp(s); a price change needs two"
        );
    }

    #[test]
    fn a_copy_delayed_by_one_second_leads_by_one_second() {
        // x moves at each second; y shows the same moves a second later.
        let n = 200;
        let xt: Vec<i64> = (0..n).map(|k| k * 1_000_000).collect();
        let xp: Vec<f64> = (0..n)
            .map(|k| 100.0 + ((k * 7919) % 13) as f64 * 0.01)
            .collect();
        let yt: Vec<i64> = xt.iter().map(|t| t + 1_000_000).collect();
        let (x, y) = (ticks(&xt, &xp, "x").unwrap(), ticks(&yt, &xp, "y").unwrap());
        let found = summary(&curve(&x, &y, &[-2000, -1000, 0, 1000, 2000]));
        assert_eq!(found.lead_ms, Some(1000.0));
        assert!((found.rho_lead.unwrap() - 1.0).abs() < 1e-12);
        assert!(found.llr.unwrap() > 1.0);
    }

    #[test]
    fn a_flat_price_has_no_correlation() {
        let x = ticks(&[0, 1, 2], &[1.0, 2.0, 3.0], "x").unwrap();
        let y = ticks(&[0, 1, 2], &[5.0, 5.0, 5.0], "y").unwrap();
        let found = summary(&curve(&x, &y, &[-1, 0, 1]));
        assert_eq!(
            (found.lead_ms, found.rho_lead, found.rho_0, found.llr),
            (None, None, None, None)
        );
    }
}
