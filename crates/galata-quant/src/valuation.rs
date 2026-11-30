//! **Valuing a book: exposure by factor, greeks in USD, the options' stress
//! losses and an expiry's implied discount** (0.4.0, `consolidate-valuation`).
//!
//! Moved unchanged from galata-risk, where each was computed before
//! (`book-risk`, `extend-book-risk`, `option-risk`), and held to what it
//! computed there on a recorded book (`testdata/valuation/`).
//!
//! **The inputs are plain**: a holding is a factor, a leg and its signed units
//! of that factor, already named. How a venue's instrument becomes a factor
//! and units (a Derive name's first field, a HIP-3 dex, a wrapped token's
//! alias) is the caller's, so nothing here knows a venue.
//!
//! - **exposure**: each factor's exposure in USD by leg, its net summed in the
//!   holdings' order, and the gross, Σ|exposure| over holdings **before**
//!   netting. A holding whose factor has no price is named, never guessed,
//!   and while any is named the gross is not stated;
//! - **USD greeks**: delta $ = amount·δ·S, gamma $ per 1% = amount·Γ·S²·0.01,
//!   vega $ per point = amount·vega, theta $ per day = amount·θ, from the
//!   venue-stated greeks per contract;
//! - **stress losses**: the 1-day gamma loss at 99%, ½·max(0, −Γ)·(z₀.₉₉·σ·S)²,
//!   and the vega loss, |Σ vega| × a shock in volatility points;
//! - **implied discount**: the median of mark ÷ undiscounted value over an
//!   expiry's options valued at or above a floor of the forward, 1 when none
//!   is, and never above 1.

use std::collections::BTreeMap;

use crate::var::Z99;

/// How a holding is held.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Leg {
    /// A spot balance or collateral asset.
    Spot,
    /// A perpetual (or any linear holding).
    Perp,
    /// An option, its units already its delta.
    Option,
}

/// One holding, named: its factor, how it is held, and its signed units of
/// the factor.
#[derive(Debug, Clone, PartialEq)]
pub struct Held {
    /// How a holding left unvalued is named.
    pub what: String,
    pub factor: String,
    pub leg: Leg,
    pub units: f64,
}

/// One factor's exposure in USD by leg, and its net.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Legs {
    pub spot: f64,
    pub perp: f64,
    pub options: f64,
    /// The factor's exposure summed in the holdings' order.
    pub net: f64,
}

/// A holding with no exposure figure, and why.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct Unvalued {
    pub what: String,
    pub why: String,
}

/// One holding's exposure, in the order read.
#[derive(Debug, Clone, PartialEq)]
pub struct Valued {
    pub held: Held,
    /// Its exposure in USD: units × its factor's price.
    pub usd: f64,
}

/// A book's exposure.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Exposure {
    /// Each factor that could be valued, by leg and net.
    pub by_factor: BTreeMap<String, Legs>,
    /// Σ|exposure| over holdings before netting; `None` while any holding is
    /// unvalued.
    pub gross: Option<f64>,
    /// Each valued holding, in the order read.
    pub valued: Vec<Valued>,
    /// What could not be valued, sorted.
    pub unvalued: Vec<Unvalued>,
}

/// **A book's exposure** from its holdings and each factor's price in USD.
pub fn exposure(held: &[Held], prices: &BTreeMap<String, f64>) -> Exposure {
    let mut out = Exposure::default();
    let mut gross = 0.0;
    for h in held {
        let Some(price) = prices.get(&h.factor).copied() else {
            out.unvalued.push(Unvalued {
                what: h.what.clone(),
                why: format!("no price for its factor {}", h.factor),
            });
            continue;
        };
        let usd = h.units * price;
        gross += usd.abs();
        let legs = out.by_factor.entry(h.factor.clone()).or_default();
        legs.net += usd;
        match h.leg {
            Leg::Spot => legs.spot += usd,
            Leg::Perp => legs.perp += usd,
            Leg::Option => legs.options += usd,
        }
        out.valued.push(Valued {
            held: h.clone(),
            usd,
        });
    }
    out.unvalued.sort();
    out.gross = out.unvalued.is_empty().then_some(gross);
    out
}

/// An option's greeks per contract, as its venue states them; `None` where it
/// states none.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Greeks {
    pub delta: Option<f64>,
    /// Per USD of the underlying.
    pub gamma: Option<f64>,
    /// USD per volatility point.
    pub vega: Option<f64>,
    /// USD per day.
    pub theta: Option<f64>,
}

/// A holding's greeks in USD.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct UsdGreeks {
    pub delta: Option<f64>,
    pub gamma_1pct: Option<f64>,
    pub vega_point: Option<f64>,
    pub theta_day: Option<f64>,
}

/// **A holding's greeks in USD** at the underlying's mark `s`, from its signed
/// amount and its venue-stated greeks per contract.
pub fn usd_greeks(amount: f64, greeks: Greeks, s: f64) -> UsdGreeks {
    UsdGreeks {
        delta: greeks.delta.map(|d| amount * d * s),
        gamma_1pct: greeks.gamma.map(|g| amount * g * s * s * 0.01),
        vega_point: greeks.vega.map(|v| amount * v),
        theta_day: greeks.theta.map(|t| amount * t),
    }
}

/// **The 1-day gamma loss at 99%** of an underlying's options: ½·max(0, −Γ)·
/// (z₀.₉₉·σ·S)², with Γ their summed gamma, σ the daily volatility and S the
/// price. Long gamma loses nothing.
pub fn gamma_loss_99(gamma: f64, sigma: f64, price: f64) -> f64 {
    0.5 * (-gamma).max(0.0) * (Z99 * sigma * price).powi(2)
}

/// **The vega loss** of an underlying's options at a shock in volatility
/// points: |Σ vega| × the shock.
pub fn vega_loss(vega: f64, shock_points: f64) -> f64 {
    vega.abs() * shock_points
}

/// One option of an expiry, for its implied discount.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Marked {
    /// The venue's mark.
    pub mark: f64,
    /// Its undiscounted Black-76 value.
    pub value: f64,
    pub forward: f64,
}

/// **An expiry's discount factor, implied by its options' marks**: the median
/// of mark ÷ value over the options valued at or above `floor` × the forward;
/// 1 when there is none; never above 1, nor below the smallest positive
/// number.
pub fn implied_discount(options: &[Marked], floor: f64) -> f64 {
    let mut ratios: Vec<f64> = options
        .iter()
        .filter(|o| o.value >= floor * o.forward)
        .map(|o| o.mark / o.value)
        .collect();
    if ratios.is_empty() {
        return 1.0;
    }
    ratios.sort_by(f64::total_cmp);
    let n = ratios.len();
    let median = if n % 2 == 1 {
        ratios[n / 2]
    } else {
        0.5 * (ratios[n / 2 - 1] + ratios[n / 2])
    };
    median.clamp(f64::MIN_POSITIVE, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn held(factor: &str, leg: Leg, units: f64) -> Held {
        Held {
            what: format!("{factor} {leg:?}"),
            factor: factor.into(),
            leg,
            units,
        }
    }

    fn prices(pairs: &[(&str, f64)]) -> BTreeMap<String, f64> {
        pairs.iter().map(|(f, p)| (f.to_string(), *p)).collect()
    }

    #[test]
    fn a_hedge_across_venues_nets_and_the_gross_does_not() {
        let e = exposure(
            &[held("BTC", Leg::Perp, 2.0), held("BTC", Leg::Perp, -0.5)],
            &prices(&[("BTC", 60_000.0)]),
        );
        assert_eq!(e.by_factor["BTC"].perp, 90_000.0);
        assert_eq!(e.by_factor["BTC"].net, 90_000.0);
        assert_eq!(e.gross, Some(150_000.0));
    }

    #[test]
    fn spot_beside_a_perpetual() {
        let e = exposure(
            &[
                held("HYPE", Leg::Spot, 100.0),
                held("HYPE", Leg::Perp, 50.0),
            ],
            &prices(&[("HYPE", 40.0)]),
        );
        let h = e.by_factor["HYPE"];
        assert_eq!((h.spot, h.perp, h.net), (4_000.0, 2_000.0, 6_000.0));
    }

    #[test]
    fn a_holding_with_no_price_is_named_and_no_gross_is_stated() {
        let e = exposure(
            &[held("PURR", Leg::Spot, 10.0), held("BTC", Leg::Perp, 1.0)],
            &prices(&[("BTC", 60_000.0)]),
        );
        assert_eq!(e.unvalued[0].why, "no price for its factor PURR");
        assert_eq!(e.by_factor["BTC"].net, 60_000.0);
        assert_eq!(e.gross, None);
    }

    #[test]
    fn a_short_calls_greeks_in_usd() {
        let g = usd_greeks(
            -2.0,
            Greeks {
                delta: Some(0.4),
                gamma: Some(0.0005),
                vega: Some(3.0),
                theta: Some(-1.5),
            },
            2_000.0,
        );
        let near = |x: Option<f64>, y: f64| (x.unwrap() - y).abs() < 1e-9;
        assert!(near(g.delta, -1_600.0));
        assert!(near(g.gamma_1pct, -40.0));
        assert!(near(g.vega_point, -6.0));
        assert!(near(g.theta_day, 3.0));
        // A greek not stated is absent, not zero.
        let none = usd_greeks(1.0, Greeks::default(), 2_000.0);
        assert_eq!(none, UsdGreeks::default());
    }

    #[test]
    fn long_gamma_has_no_gamma_loss_and_a_vega_shock_is_its_size() {
        assert_eq!(gamma_loss_99(0.001, 0.03, 90_000.0), 0.0);
        assert!(gamma_loss_99(-0.001, 0.03, 90_000.0) > 0.0);
        assert_eq!(vega_loss(-120.0, 5.0), 600.0);
    }

    #[test]
    fn no_option_to_imply_a_discount_is_one_and_it_never_exceeds_one() {
        let tiny = Marked {
            mark: 0.01,
            value: 0.02,
            forward: 90_000.0,
        };
        assert_eq!(implied_discount(&[tiny], 0.001), 1.0);
        assert_eq!(implied_discount(&[], 0.001), 1.0);
        let rich = Marked {
            mark: 110.0,
            value: 100.0,
            forward: 3_000.0,
        };
        assert_eq!(implied_discount(&[rich], 0.001), 1.0);
        let two = [
            Marked {
                mark: 99.0,
                value: 100.0,
                forward: 3_000.0,
            },
            Marked {
                mark: 98.0,
                value: 100.0,
                forward: 3_000.0,
            },
        ];
        assert!((implied_discount(&two, 0.001) - 0.985).abs() < 1e-12);
    }
}
