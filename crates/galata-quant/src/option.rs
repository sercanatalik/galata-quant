//! **European options on a forward: Black-76, and its greeks as Derive states
//! them.**
//!
//! - value = D·B, where B = ω·[F·N(ω·d1) − K·N(ω·d2)] is the undiscounted
//!   price, d1 = ln(F/K)/(σ√T) + σ√T/2, d2 = d1 − σ√T, and ω is +1 for a call
//!   and −1 for a put;
//! - the greeks are those of B, the undiscounted forward price, because that
//!   is what Derive prints (`add-option-pricing`, design D3, settled against
//!   346 recorded BTC and ETH options):
//!   - delta = ∂B/∂F = ω·N(ω·d1);
//!   - gamma = ∂²B/∂F² = n(d1)/(F·σ√T), per USD of the forward;
//!   - vega = ∂B/∂σ × 0.01 = F·n(d1)·√T/100, USD per volatility point;
//!   - theta = −∂B/∂T / 365 = −F·n(d1)·σ/(2√T)/365, USD per calendar day.
//!
//!   **No greek depends on the discount factor**; it scales the value only.
//!
//! The forward and the discount factor are arguments, never derived from a
//! spot, a rate or a carry. Time to expiry is an argument in years, so nothing
//! here reads a clock.
//!
//! **Limits** (design D4), as the formula's own and not as another method:
//! - σ√T = 0: the discounted intrinsic value, delta the undiscounted step (ω
//!   strictly in the money, 0 otherwise), gamma, vega and theta 0;
//! - K = 0: a call is worth D·F with delta 1, a put nothing.
//!
//! **Refused**, naming the input: a forward that is not positive, a negative
//! strike, volatility or time to expiry, a discount factor outside (0, 1], and
//! anything not finite.
//!
//! # Equivalence
//!
//! Held to the previous reference implementation of Black-76, its price
//! and its automatic-differentiation greeks (`testdata/option/`), and to
//! recorded public Derive tickers (design D5).

use crate::Refused;

/// Days in the year theta is stated per: Derive's calendar year.
pub const DAYS_PER_YEAR: f64 = 365.0;

/// One volatility point, as a fraction: vega is stated per point.
pub const VOL_POINT: f64 = 0.01;

/// Which side of an option is held.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Right {
    Call,
    Put,
}

impl Right {
    /// ω: +1 for a call, −1 for a put.
    pub fn sign(self) -> f64 {
        match self {
            Right::Call => 1.0,
            Right::Put => -1.0,
        }
    }
}

/// One option's value and greeks, per unit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Priced {
    /// D·B, in the forward's currency.
    pub value: f64,
    /// ∂B/∂F.
    pub delta: f64,
    /// ∂²B/∂F², per unit of the forward.
    pub gamma: f64,
    /// ∂B/∂σ per volatility point.
    pub vega: f64,
    /// −∂B/∂T per calendar day.
    pub theta: f64,
}

/// The standard normal CDF on fdlibm: its erf, and below −1.25 (in erf's argument) half of fdlibm's erfc,
/// where 1 + erf would be a difference of two numbers near one and lose the
/// lower tail's digits.
fn cdf(x: f64) -> f64 {
    let z = x * std::f64::consts::FRAC_1_SQRT_2;
    if z <= -1.25 {
        return 0.5 * libm::erfc(-z);
    }
    0.5 * (1.0 + libm::erf(z))
}

/// The standard normal density.
fn pdf(x: f64) -> f64 {
    (-0.5 * x * x).exp() / (2.0 * std::f64::consts::PI).sqrt()
}

fn check(name: &str, x: f64, ok: bool, must: &str) -> Result<(), Refused> {
    if !x.is_finite() {
        return Err(Refused::new(format!("{name}={x} is not finite")));
    }
    if !ok {
        return Err(Refused::new(format!("{name}={x} must be {must}")));
    }
    Ok(())
}

/// Black-76: an option's value on the forward, discounted by `discount`, and
/// the greeks of its undiscounted price. `expiry` is in years, `vol` a
/// fraction per year.
pub fn black76(
    right: Right,
    forward: f64,
    strike: f64,
    expiry: f64,
    vol: f64,
    discount: f64,
) -> Result<Priced, Refused> {
    check("forward", forward, forward > 0.0, "positive")?;
    check("strike", strike, strike >= 0.0, "zero or more")?;
    check(
        "expiry",
        expiry,
        expiry >= 0.0,
        "zero or more (an option past its expiry is settled, not priced)",
    )?;
    check("vol", vol, vol >= 0.0, "zero or more")?;
    check(
        "discount",
        discount,
        discount > 0.0 && discount <= 1.0,
        "inside (0, 1]",
    )?;

    let w = right.sign();
    if strike == 0.0 {
        let (b, delta) = match right {
            Right::Call => (forward, 1.0),
            Right::Put => (0.0, 0.0),
        };
        return Ok(Priced {
            value: discount * b,
            delta,
            gamma: 0.0,
            vega: 0.0,
            theta: 0.0,
        });
    }
    let sqrt_t = expiry.sqrt();
    let st = vol * sqrt_t;
    if st == 0.0 {
        let intrinsic = (w * (forward - strike)).max(0.0);
        let delta = if intrinsic > 0.0 { w } else { 0.0 };
        return Ok(Priced {
            value: discount * intrinsic,
            delta,
            gamma: 0.0,
            vega: 0.0,
            theta: 0.0,
        });
    }
    let d1 = (forward / strike).ln() / st + 0.5 * st;
    let d2 = d1 - st;
    let b = w * (forward * cdf(w * d1) - strike * cdf(w * d2));
    let density = pdf(d1);
    Ok(Priced {
        // A deep out-of-the-money B can round a hair under zero.
        value: discount * b.max(0.0),
        delta: w * cdf(w * d1),
        gamma: density / (forward * st),
        vega: forward * density * sqrt_t * VOL_POINT,
        theta: -forward * density * vol / (2.0 * sqrt_t) / DAYS_PER_YEAR,
    })
}

/// One holding of an option, as [`revalue`] takes it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Leg {
    /// Signed units held: negative is short.
    pub amount: f64,
    pub right: Right,
    pub strike: f64,
    /// Years to expiry.
    pub expiry: f64,
    /// Its own implied volatility, held at every shock (sticky strike).
    pub vol: f64,
    /// Its forward today; a shock scales it.
    pub forward: f64,
    pub discount: f64,
}

/// A leg's amount-weighted value, delta and gamma at one shock.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Held {
    /// amount × value.
    pub value: f64,
    /// amount × delta: units of the underlying.
    pub delta: f64,
    /// amount × gamma: units of the underlying per unit of the forward.
    pub gamma: f64,
}

/// Every leg at one spot shock, and their sum.
#[derive(Debug, Clone, PartialEq)]
pub struct Shocked {
    /// The relative move of spot: −0.1 is down ten per cent.
    pub shock: f64,
    /// The legs' sum.
    pub total: Held,
    /// Each leg, in the order given.
    pub legs: Vec<Held>,
}

/// The legs revalued at each relative spot shock (design D6): each leg's
/// forward scaled by 1 + shock, its volatility, expiry and discount held.
///
/// **A leg that cannot be valued refuses the whole grid**, naming the leg: a
/// grid with a leg left out would understate exactly the risk it exists to
/// show.
pub fn revalue(legs: &[Leg], shocks: &[f64]) -> Result<Vec<Shocked>, Refused> {
    for (i, leg) in legs.iter().enumerate() {
        if !leg.amount.is_finite() {
            return Err(Refused::new(format!(
                "leg {i}: amount={} is not finite",
                leg.amount
            )));
        }
    }
    shocks
        .iter()
        .map(|&shock| {
            check(
                "shock",
                shock,
                shock > -1.0,
                "above -1 (a forward of zero or less)",
            )?;
            let mut total = Held {
                value: 0.0,
                delta: 0.0,
                gamma: 0.0,
            };
            let held = legs
                .iter()
                .enumerate()
                .map(|(i, leg)| {
                    let p = black76(
                        leg.right,
                        leg.forward * (1.0 + shock),
                        leg.strike,
                        leg.expiry,
                        leg.vol,
                        leg.discount,
                    )
                    .map_err(|e| Refused::new(format!("leg {i}: {e}")))?;
                    let h = Held {
                        value: leg.amount * p.value,
                        delta: leg.amount * p.delta,
                        gamma: leg.amount * p.gamma,
                    };
                    total.value += h.value;
                    total.delta += h.delta;
                    total.gamma += h.gamma;
                    Ok(h)
                })
                .collect::<Result<Vec<_>, Refused>>()?;
            Ok(Shocked {
                shock,
                total,
                legs: held,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(got: f64, want: f64, rel: f64) {
        assert!(
            (got - want).abs() <= rel * want.abs().max(1e-300),
            "got {got}, want {want} within {rel} relative"
        );
    }

    fn atm() -> Priced {
        black76(Right::Call, 2000.0, 2000.0, 30.0 / 365.0, 0.6, 1.0).unwrap()
    }

    #[test]
    fn an_at_the_money_call() {
        let p = atm();
        assert!((p.value - 137.0788).abs() < 1e-4, "{}", p.value);
    }

    #[test]
    fn the_at_the_money_calls_greeks() {
        let p = atm();
        close(p.delta, 0.534270, 1e-5);
        close(p.gamma, 0.00115534, 1e-5);
        close(p.vega, 2.27902, 1e-5);
        close(p.theta, -2.27902, 1e-5);
    }

    #[test]
    fn the_same_arguments_give_the_same_figures() {
        assert_eq!(atm(), atm());
    }

    #[test]
    fn put_call_parity() {
        let c = black76(Right::Call, 2100.0, 2000.0, 0.25, 0.5, 0.99).unwrap();
        let p = black76(Right::Put, 2100.0, 2000.0, 0.25, 0.5, 0.99).unwrap();
        close(c.value - p.value, 99.0, 1e-9);
        // The undiscounted deltas differ by one.
        close(c.delta - p.delta, 1.0, 1e-12);
        assert_eq!(c.gamma, p.gamma);
        assert_eq!(c.vega, p.vega);
        assert_eq!(c.theta, p.theta);
    }

    #[test]
    fn the_discount_factor_moves_the_value_and_no_greek() {
        let one = atm();
        let d = black76(Right::Call, 2000.0, 2000.0, 30.0 / 365.0, 0.6, 0.99).unwrap();
        close(d.value, 0.99 * one.value, 1e-15);
        assert_eq!(
            (d.delta, d.gamma, d.vega, d.theta),
            (one.delta, one.gamma, one.vega, one.theta)
        );
    }

    #[test]
    fn a_call_at_expiry_in_the_money() {
        let p = black76(Right::Call, 2200.0, 2000.0, 0.0, 0.6, 0.98).unwrap();
        close(p.value, 196.0, 1e-12);
        assert_eq!((p.delta, p.gamma, p.vega, p.theta), (1.0, 0.0, 0.0, 0.0));
    }

    #[test]
    fn a_put_at_expiry_out_of_the_money() {
        let p = black76(Right::Put, 2200.0, 2000.0, 0.0, 0.6, 1.0).unwrap();
        assert_eq!(
            p,
            Priced {
                value: 0.0,
                delta: 0.0,
                gamma: 0.0,
                vega: 0.0,
                theta: 0.0
            }
        );
    }

    #[test]
    fn a_put_with_no_volatility_in_the_money() {
        let p = black76(Right::Put, 1800.0, 2000.0, 0.5, 0.0, 1.0).unwrap();
        assert_eq!((p.value, p.delta), (200.0, -1.0));
    }

    #[test]
    fn a_zero_strike_call() {
        let p = black76(Right::Call, 2000.0, 0.0, 0.5, 0.6, 0.99).unwrap();
        close(p.value, 1980.0, 1e-15);
        assert_eq!(p.delta, 1.0);
        let put = black76(Right::Put, 2000.0, 0.0, 0.5, 0.6, 0.99).unwrap();
        assert_eq!(put.value, 0.0);
    }

    fn refused(r: Result<Priced, Refused>) -> String {
        r.expect_err("should be refused").reason
    }

    #[test]
    fn an_expiry_in_the_past() {
        let why = refused(black76(Right::Call, 2000.0, 2000.0, -0.001, 0.6, 1.0));
        assert!(
            why.starts_with("expiry=-0.001 must be zero or more"),
            "{why}"
        );
    }

    #[test]
    fn a_volatility_that_is_not_a_number() {
        let why = refused(black76(Right::Call, 2000.0, 2000.0, 0.1, f64::NAN, 1.0));
        assert_eq!(why, "vol=NaN is not finite");
    }

    #[test]
    fn each_impossible_input_is_named() {
        let cases = [
            (
                black76(Right::Call, 0.0, 2000.0, 0.1, 0.6, 1.0),
                "forward=0 must be positive",
            ),
            (
                black76(Right::Call, 2000.0, -1.0, 0.1, 0.6, 1.0),
                "strike=-1 must be zero or more",
            ),
            (
                black76(Right::Call, 2000.0, 2000.0, 0.1, -0.1, 1.0),
                "vol=-0.1 must be zero or more",
            ),
            (
                black76(Right::Call, 2000.0, 2000.0, 0.1, 0.6, 0.0),
                "discount=0 must be inside (0, 1]",
            ),
            (
                black76(Right::Call, 2000.0, 2000.0, 0.1, 0.6, 1.01),
                "discount=1.01 must be inside (0, 1]",
            ),
            (
                black76(Right::Call, f64::INFINITY, 2000.0, 0.1, 0.6, 1.0),
                "forward=inf is not finite",
            ),
        ];
        for (got, want) in cases {
            assert_eq!(refused(got), want);
        }
    }

    fn straddle() -> Vec<Leg> {
        [Right::Call, Right::Put]
            .map(|right| Leg {
                amount: -10.0,
                right,
                strike: 2000.0,
                expiry: 7.0 / 365.0,
                vol: 0.6,
                forward: 2000.0,
                discount: 1.0,
            })
            .to_vec()
    }

    #[test]
    fn a_short_straddle_across_shocks() {
        let legs = straddle();
        let grid = revalue(&legs, &[-0.1, 0.0, 0.1]).unwrap();
        let one = |right, f| black76(right, f, 2000.0, 7.0 / 365.0, 0.6, 1.0).unwrap();

        let at = &grid[1];
        let sum = one(Right::Call, 2000.0).value + one(Right::Put, 2000.0).value;
        close(at.total.value, -10.0 * sum, 1e-15);
        for (s, f) in [(&grid[0], 1800.0), (&grid[2], 2200.0)] {
            let delta = one(Right::Call, f).delta + one(Right::Put, f).delta;
            close(s.total.delta, -10.0 * delta, 1e-15);
            assert_eq!(s.legs.len(), 2);
            close(s.legs[0].delta, -10.0 * one(Right::Call, f).delta, 1e-15);
        }
    }

    #[test]
    fn gamma_changes_with_spot() {
        let grid = revalue(&straddle(), &[-0.1, 0.0, 0.1]).unwrap();
        let g: Vec<f64> = grid.iter().map(|s| s.total.gamma).collect();
        assert!(g[1] < g[0] && g[1] < g[2], "{g:?}");
        assert!(g.iter().all(|x| *x < 0.0), "{g:?}");
    }

    #[test]
    fn one_leg_with_no_volatility_refuses_the_grid() {
        let mut legs = straddle();
        legs.push(Leg {
            vol: f64::NAN,
            ..legs[0]
        });
        let why = revalue(&legs, &[-0.1, 0.0, 0.1])
            .expect_err("no partial grid")
            .reason;
        assert_eq!(why, "leg 2: vol=NaN is not finite");
    }

    #[test]
    fn a_shock_through_zero_is_refused() {
        let why = revalue(&straddle(), &[-1.0]).unwrap_err().reason;
        assert!(why.starts_with("shock=-1 must be above -1"), "{why}");
    }

    #[test]
    fn no_legs_is_a_grid_of_zeros() {
        let grid = revalue(&[], &[0.0]).unwrap();
        assert_eq!(grid[0].total.value, 0.0);
        assert!(grid[0].legs.is_empty());
    }
}
