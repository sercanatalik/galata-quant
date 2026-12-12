//! **What it costs to trade, and who pushed the price**, from one
//! instrument's top of book and trades (`port-ten-signals-to-rust`).
//!
//! - [`ofi`]: Cont, Kukanov and Stoikov's (2014) order-flow imbalance by
//!   bucket, and [`impact`], their linear fit of a bucket's return on it;
//! - [`flow`]: signed trade flow by bucket, and [`amihud`], the mean of
//!   |return| per $1M traded over it;
//! - [`effective`]: each trade's effective spread against the mid before it,
//!   and the part of it the market kept a horizon later.
//!
//! The oracle is galata-research's `gr.liquidity`, on
//! `testdata/signals/liquidity.json`. Every function takes **one venue's one
//! instrument**; times are microseconds, and a bucket is named by its start
//! on the grid from the epoch.
//!
//! Rows sharing a time keep the order they were given in: the last of them is
//! the one a later row sees before it.

use crate::Refused;

/// One bucket of order-flow imbalance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OfiBucket {
    /// The bucket's start.
    pub ts: i64,
    /// Σ eₙ over the bucket's valid updates, in base units.
    pub ofi: f64,
    /// The mean of (bid size + ask size)/2 over them.
    pub depth: f64,
    /// How many valid updates it held.
    pub events: u32,
    /// 10⁴ × the log change of the last mid from the bucket before; `None`
    /// when the bucket before held no valid update.
    pub return_bps: Option<f64>,
}

fn time_order(ts: &[i64]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..ts.len()).collect();
    order.sort_by_key(|i| ts[*i]);
    order
}

/// Order-flow imbalance per bucket of width `every`, from the best bid and
/// ask.
///
/// Each update n contributes
/// eₙ = 1{Pbₙ ≥ Pbₙ₋₁}·qbₙ − 1{Pbₙ ≤ Pbₙ₋₁}·qbₙ₋₁ − 1{Paₙ ≤ Paₙ₋₁}·qaₙ + 1{Paₙ ≥ Paₙ₋₁}·qaₙ₋₁:
/// size arriving at the bid or leaving the ask pushes the price up. **No
/// term is computed across a crossed or locked state, or across a gap longer
/// than `max_gap`** (a reconnect, a stale feed): one spurious term would
/// dominate the bucket. A crossed or locked update is in no bucket.
pub fn ofi(
    ts: &[i64],
    bid_px: &[f64],
    ask_px: &[f64],
    bid_sz: &[f64],
    ask_sz: &[f64],
    every: i64,
    max_gap: i64,
) -> Vec<OfiBucket> {
    struct Open {
        ts: i64,
        ofi: f64,
        depth: f64,
        events: u32,
        last_mid: f64,
    }
    let mut buckets: Vec<Open> = Vec::new();
    let mut before: Option<usize> = None;
    for i in time_order(ts) {
        let valid = ask_px[i] > bid_px[i];
        let joined = before.is_some_and(|p| ts[i] - ts[p] <= max_gap && ask_px[p] > bid_px[p]);
        let term = match before {
            Some(p) if valid && joined => {
                let up = |now: f64, then: f64, size: f64| if now >= then { size } else { 0.0 };
                let down = |now: f64, then: f64, size: f64| if now <= then { size } else { 0.0 };
                up(bid_px[i], bid_px[p], bid_sz[i])
                    - down(bid_px[i], bid_px[p], bid_sz[p])
                    - down(ask_px[i], ask_px[p], ask_sz[i])
                    + up(ask_px[i], ask_px[p], ask_sz[p])
            }
            _ => 0.0,
        };
        before = Some(i);
        if !valid {
            continue;
        }
        let bucket = ts[i].div_euclid(every) * every;
        let (depth, mid) = ((bid_sz[i] + ask_sz[i]) / 2.0, (bid_px[i] + ask_px[i]) / 2.0);
        match buckets.last_mut() {
            Some(open) if open.ts == bucket => {
                open.ofi += term;
                open.depth += depth;
                open.events += 1;
                open.last_mid = mid;
            }
            _ => buckets.push(Open {
                ts: bucket,
                ofi: term,
                depth,
                events: 1,
                last_mid: mid,
            }),
        }
    }
    (0..buckets.len())
        .map(|k| {
            let b = &buckets[k];
            let adjacent = k > 0 && buckets[k - 1].ts == b.ts - every;
            OfiBucket {
                ts: b.ts,
                ofi: b.ofi,
                depth: b.depth / f64::from(b.events),
                events: b.events,
                return_bps: adjacent.then(|| 1e4 * (b.last_mid / buckets[k - 1].last_mid).ln()),
            }
        })
        .collect()
}

/// A linear fit of a bucket's return on its flow.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fit {
    /// The slope.
    pub beta: f64,
    /// The intercept.
    pub alpha: f64,
    /// 1 − Σ residual² / Σ (y − ȳ)²; NaN when y does not vary.
    pub r2: f64,
    /// The slope over the root of White's heteroskedasticity-consistent
    /// variance; NaN when that variance is zero.
    pub t: f64,
    /// The buckets fitted.
    pub n: usize,
}

/// OLS of y on x with an intercept, as Cont, Kukanov and Stoikov fit ΔP on
/// OFI.
///
/// x is winsorised at its `winsor` and 1 − `winsor` quantiles first
/// ([`crate::robust::quantile_nearest`]). A pair with either side absent is
/// dropped. Refused under `min_n` pairs, or with no variation in x; the
/// refusal names the two series by `x_name` and `y_name`. R² is
/// contemporaneous explanatory power, not a forecast.
pub fn impact(
    x: &[Option<f64>],
    y: &[Option<f64>],
    x_name: &str,
    y_name: &str,
    winsor: f64,
    min_n: usize,
) -> Result<Fit, Refused> {
    let (xs, ys): (Vec<f64>, Vec<f64>) = x.iter().zip(y).filter_map(|(a, b)| a.zip(*b)).unzip();
    let n = xs.len();
    if n < min_n {
        return Err(Refused::new(format!(
            "{n} buckets with both {x_name} and {y_name}, under {min_n}"
        )));
    }
    let bound = |q: f64| crate::robust::quantile_nearest(&xs, q).unwrap_or(f64::NAN);
    let (lo, hi) = (bound(1.0 - winsor), bound(winsor));
    let xs: Vec<f64> = xs.iter().map(|v| v.max(lo).min(hi)).collect();
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let (mx, my) = (mean(&xs), mean(&ys));
    let dx: Vec<f64> = xs.iter().map(|v| v - mx).collect();
    let dy: Vec<f64> = ys.iter().map(|v| v - my).collect();
    let sxx: f64 = dx.iter().map(|d| d * d).sum();
    if sxx == 0.0 {
        return Err(Refused::new(format!(
            "{x_name} does not vary over the {n} buckets"
        )));
    }
    let beta = dx.iter().zip(&dy).map(|(a, b)| a * b).sum::<f64>() / sxx;
    let alpha = my - beta * mx;
    let resid: Vec<f64> = xs
        .iter()
        .zip(&ys)
        .map(|(a, b)| b - alpha - beta * a)
        .collect();
    let syy: f64 = dy.iter().map(|d| d * d).sum();
    let r2 = if syy > 0.0 {
        1.0 - resid.iter().map(|e| e * e).sum::<f64>() / syy
    } else {
        f64::NAN
    };
    let var = dx
        .iter()
        .zip(&resid)
        .map(|(d, e)| d * d * e * e)
        .sum::<f64>()
        / (sxx * sxx);
    Ok(Fit {
        beta,
        alpha,
        r2,
        t: if var > 0.0 {
            beta / var.sqrt()
        } else {
            f64::NAN
        },
        n,
    })
}

/// One bucket of signed trade flow.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlowBucket {
    /// The bucket's start.
    pub ts: i64,
    /// Σ price × size of the trades a buyer crossed for.
    pub buy_notional: f64,
    /// Σ price × size of the trades a seller crossed for.
    pub sell_notional: f64,
    /// Their difference.
    pub signed_notional: f64,
    /// Their difference over their sum.
    pub imbalance: f64,
    /// The trades in the bucket.
    pub trade_count: u32,
    /// The last trade's price, in the order given.
    pub last_price: f64,
    /// 10⁴ × the log change of the last price from the bucket before; `None`
    /// when the bucket before held no trade.
    pub return_bps: Option<f64>,
}

/// Signed flow per bucket of width `every` that held a trade. `buy[i]` says
/// trade i's aggressor was the buyer. The trades need not be in time order:
/// a bucket's last price is the last of its trades as given.
pub fn flow(ts: &[i64], price: &[f64], size: &[f64], buy: &[bool], every: i64) -> Vec<FlowBucket> {
    let mut found: std::collections::BTreeMap<i64, (f64, f64, u32, f64)> = Default::default();
    for i in 0..ts.len() {
        let bucket =
            found
                .entry(ts[i].div_euclid(every) * every)
                .or_insert((0.0, 0.0, 0, f64::NAN));
        let notional = price[i] * size[i];
        if buy[i] {
            bucket.0 += notional;
        } else {
            bucket.1 += notional;
        }
        bucket.2 += 1;
        bucket.3 = price[i];
    }
    let mut out: Vec<FlowBucket> = Vec::with_capacity(found.len());
    for (ts, (buy, sell, count, last)) in found {
        let return_bps = out
            .last()
            .filter(|b| b.ts == ts - every)
            .map(|b| 1e4 * (last / b.last_price).ln());
        out.push(FlowBucket {
            ts,
            buy_notional: buy,
            sell_notional: sell,
            signed_notional: buy - sell,
            imbalance: (buy - sell) / (buy + sell),
            trade_count: count,
            last_price: last,
            return_bps,
        });
    }
    out
}

/// Amihud's illiquidity: the mean of |return| in bps per $1M traded, over the
/// buckets with a return and notional, and how many those were. `None` when
/// there is none.
pub fn amihud(buckets: &[FlowBucket]) -> Option<(f64, usize)> {
    let ratios: Vec<f64> = buckets
        .iter()
        .filter_map(|b| {
            let traded = (b.buy_notional + b.sell_notional) / 1e6;
            b.return_bps
                .filter(|_| traded > 0.0)
                .map(|r| r.abs() / traded)
        })
        .collect();
    (!ratios.is_empty()).then(|| {
        (
            ratios.iter().sum::<f64>() / ratios.len() as f64,
            ratios.len(),
        )
    })
}

/// What one trade cost.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Cost {
    /// The mid of the last quote strictly before the trade, no older than the
    /// tolerance.
    pub mid: Option<f64>,
    /// 2q(p − mid)/mid in bps, q = +1 for a buy.
    pub effective_bps: Option<f64>,
    /// When the impact is known: the trade's time plus the horizon.
    pub known_ts: i64,
    /// The effective spread less the spread realized against the mid at
    /// `known_ts`: the part the market kept.
    pub impact_bps: Option<f64>,
}

/// Each trade's effective spread and its price impact `horizon` later, in the
/// trades' order.
///
/// A trade's mid is that of the last quote **strictly before** it and no
/// older than `tolerance`; the later mid is the last at or before
/// `ts + horizon`, no older than `tolerance` then. The impact measures a cost
/// afterwards and is known only at `known_ts`: it is never a signal at the
/// trade.
pub fn effective(
    trade_ts: &[i64],
    price: &[f64],
    buy: &[bool],
    quote_ts: &[i64],
    mid: &[f64],
    tolerance: i64,
    horizon: i64,
) -> Vec<Cost> {
    let order = time_order(quote_ts);
    let times: Vec<i64> = order.iter().map(|i| quote_ts[*i]).collect();
    // The last quote before `at` (or at it, when `exact`), within the tolerance.
    let last = |at: i64, exact: bool| -> Option<f64> {
        let k = times.partition_point(|t| if exact { *t <= at } else { *t < at });
        (k > 0 && at - times[k - 1] <= tolerance).then(|| mid[order[k - 1]])
    };
    (0..trade_ts.len())
        .map(|i| {
            let q = if buy[i] { 1.0 } else { -1.0 };
            let known_ts = trade_ts[i] + horizon;
            let before = last(trade_ts[i], false);
            let effective_bps = before.map(|m| 2.0 * q * (price[i] - m) / m * 1e4);
            let realized = before
                .zip(last(known_ts, true))
                .map(|(m, later)| 2.0 * q * (price[i] - later) / m * 1e4);
            Cost {
                mid: before,
                effective_bps,
                known_ts,
                impact_bps: effective_bps.zip(realized).map(|(e, r)| e - r),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn size_arriving_at_the_bid_is_positive_flow() {
        // The bid's size grows from 1 to 4 at an unchanged price; the ask is still.
        let found = ofi(
            &[0, 1_000_000],
            &[99.0, 99.0],
            &[101.0, 101.0],
            &[1.0, 4.0],
            &[2.0, 2.0],
            10_000_000,
            5_000_000,
        );
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].ofi, 3.0);
        assert_eq!(found[0].events, 2);
        assert_eq!(found[0].return_bps, None);
    }

    #[test]
    fn no_term_across_a_gap_or_a_crossed_state() {
        let found = ofi(
            &[0, 6_000_000, 7_000_000, 8_000_000],
            &[99.0, 99.0, 102.0, 99.0],
            &[101.0, 101.0, 101.0, 101.0],
            &[1.0, 4.0, 4.0, 9.0],
            &[2.0, 2.0, 2.0, 2.0],
            10_000_000,
            5_000_000,
        );
        // The second follows a 6 s gap, the third is crossed, the fourth follows it.
        assert_eq!(found[0].ofi, 0.0);
        assert_eq!(found[0].events, 3);
    }

    #[test]
    fn a_buy_above_the_mid_pays_the_spread() {
        let found = effective(
            &[1_000_000],
            &[100.5],
            &[true],
            &[0, 5_500_000],
            &[100.0, 100.2],
            2_000_000,
            5_000_000,
        );
        assert!((found[0].effective_bps.unwrap() - 100.0).abs() < 1e-9);
        assert_eq!(found[0].known_ts, 6_000_000);
        // Realized against 100.2: 60 bps; the market kept 40.
        assert!((found[0].impact_bps.unwrap() - 40.0).abs() < 1e-9);
    }

    #[test]
    fn a_quote_at_the_trade_s_own_time_is_not_before_it() {
        let found = effective(&[0], &[1.0], &[true], &[0], &[1.0], 2_000_000, 5_000_000);
        assert_eq!(found[0].mid, None);
        assert_eq!(found[0].impact_bps, None);
    }

    #[test]
    fn a_bucket_after_a_hole_has_no_return() {
        let found = flow(
            &[0, 1_000_000, 25_000_000],
            &[100.0, 101.0, 102.0],
            &[1.0, 1.0, 1.0],
            &[true, false, true],
            10_000_000,
        );
        assert_eq!(found.len(), 2);
        assert_eq!(found[0].signed_notional, -1.0);
        assert_eq!(found[0].last_price, 101.0);
        assert_eq!(found[1].return_bps, None);
        assert_eq!(amihud(&found), None);
    }

    #[test]
    fn too_few_buckets_are_refused_by_name() {
        let x = vec![Some(1.0); 5];
        assert_eq!(
            impact(&x, &x, "imbalance", "return_bps", 0.999, 100)
                .unwrap_err()
                .reason,
            "5 buckets with both imbalance and return_bps, under 100"
        );
    }
}
