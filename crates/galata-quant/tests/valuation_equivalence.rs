//! **Held to galata-risk, as it computed before the move**
//! (`consolidate-valuation`, `valuation-math`).
//!
//! `testdata/valuation/` was written by galata-datawatch's
//! `crates/galata-risk/tests/valuation_oracle.rs` at `cac8912`, before any of
//! this moved: a synthetic book of Hyperliquid perpetuals (one HIP-3), a
//! Derive perpetual and options with stated greeks, spot holdings with an
//! alias and a stablecoin, a holding with no price, and an option with no
//! greeks. Every figure is held within a relative 1e-12. A failure names the
//! file and the figure.

use std::collections::BTreeMap;
use std::path::PathBuf;

use galata_quant::valuation::{
    Greeks, Held, Leg, Marked, exposure, gamma_loss_99, implied_discount, usd_greeks, vega_loss,
};
use serde_json::Value;

const RELATIVE: f64 = 1e-12;

fn fixture(name: &str) -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/valuation")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap()
}

fn close(got: f64, want: f64, what: &str) {
    assert!(
        (got - want).abs() <= RELATIVE * want.abs().max(1e-300),
        "{what}: {got} != {want}"
    );
}

fn leg(word: &str) -> Leg {
    match word {
        "spot" => Leg::Spot,
        "perp" => Leg::Perp,
        "option" => Leg::Option,
        other => panic!("leg {other}"),
    }
}

#[test]
fn the_fold_is_galata_risks() {
    let f = fixture("exposure.json");
    let held: Vec<Held> = f["held"]
        .as_array()
        .unwrap()
        .iter()
        .map(|h| Held {
            what: h["what"].as_str().unwrap().into(),
            factor: h["factor"].as_str().unwrap().into(),
            leg: leg(h["leg"].as_str().unwrap()),
            units: h["units"].as_f64().unwrap(),
        })
        .collect();
    let prices: BTreeMap<String, f64> = f["prices"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| (k.clone(), v.as_f64().unwrap()))
        .collect();
    let e = exposure(&held, &prices);
    let want = f["exposures"].as_object().unwrap();
    assert_eq!(e.by_factor.len(), want.len(), "the same factors");
    for (factor, value) in want {
        let legs = e.by_factor[factor];
        close(legs.net, value.as_f64().unwrap(), &format!("{factor} net"));
        let b = &f["breakdown"][factor];
        close(
            legs.spot,
            b["spot"].as_f64().unwrap(),
            &format!("{factor} spot"),
        );
        close(
            legs.perp,
            b["perp"].as_f64().unwrap(),
            &format!("{factor} perp"),
        );
        close(
            legs.options,
            b["options"].as_f64().unwrap(),
            &format!("{factor} options"),
        );
        close(
            legs.spot + legs.perp + legs.options,
            b["net"].as_f64().unwrap(),
            &format!("{factor} breakdown net"),
        );
    }
    // galata-risk's own reasons include those its naming gave: the price one
    // is this fold's.
    let named: Vec<&str> = f["unmeasured"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|u| u["why"].as_str().unwrap().starts_with("no price"))
        .map(|u| u["why"].as_str().unwrap())
        .collect();
    let ours: Vec<&str> = e.unvalued.iter().map(|u| u.why.as_str()).collect();
    assert_eq!(ours, named);
    assert_eq!(e.gross, None, "no gross while a holding is unvalued");
    // With every holding priced, the gross is Σ|exposure| before netting.
    let priced: Vec<Held> = held
        .iter()
        .filter(|h| prices.contains_key(&h.factor))
        .cloned()
        .collect();
    let all = exposure(&priced, &prices);
    let gross: f64 = priced
        .iter()
        .map(|h| (h.units * prices[&h.factor]).abs())
        .sum();
    close(all.gross.unwrap(), gross, "gross");
}

#[test]
fn the_greeks_in_usd_are_galata_risks() {
    let f = fixture("greeks.json");
    for u in f["underlyings"].as_array().unwrap() {
        let factor = u["factor"].as_str().unwrap();
        let mark = u["mark"].as_f64().unwrap();
        let mut sum = [Some(0.0); 4];
        for o in u["options"].as_array().unwrap() {
            let g = usd_greeks(
                o["amount"].as_f64().unwrap(),
                Greeks {
                    delta: o["delta"].as_f64(),
                    gamma: o["gamma"].as_f64(),
                    vega: o["vega"].as_f64(),
                    theta: o["theta"].as_f64(),
                },
                mark,
            );
            // An underlying's greek is absent when any option's is.
            for (s, x) in sum
                .iter_mut()
                .zip([g.delta, g.gamma_1pct, g.vega_point, g.theta_day])
            {
                *s = s.zip(x).map(|(a, b)| a + b);
            }
        }
        for (i, key) in ["delta", "gamma_1pct", "vega_point", "theta_day"]
            .iter()
            .enumerate()
        {
            match (sum[i], u[key].as_f64()) {
                (Some(got), Some(want)) => close(got, want, &format!("{factor} {key}")),
                (None, None) => {}
                (got, want) => panic!("{factor} {key}: {got:?} != {want:?}"),
            }
        }
    }
}

#[test]
fn the_stress_losses_are_galata_risks() {
    let f = fixture("stress.json");
    let shock = f["vega_shock_points"].as_f64().unwrap();
    for u in f["underlyings"].as_array().unwrap() {
        let factor = u["factor"].as_str().unwrap();
        if let (Some(g), Some(s), Some(p), Some(want)) = (
            u["gamma"].as_f64(),
            u["sigma"].as_f64(),
            u["price"].as_f64(),
            u["gamma_loss_99"].as_f64(),
        ) {
            close(
                gamma_loss_99(g, s, p),
                want,
                &format!("{factor} gamma loss"),
            );
        }
        if let (Some(v), Some(want)) = (u["vega"].as_f64(), u["vega_loss"].as_f64()) {
            close(vega_loss(v, shock), want, &format!("{factor} vega loss"));
        }
    }
}

#[test]
fn the_implied_discounts_are_galata_risks() {
    let f = fixture("discount.json");
    let floor = f["floor"].as_f64().unwrap();
    for e in f["expiries"].as_array().unwrap() {
        let options: Vec<Marked> = e["options"]
            .as_array()
            .unwrap()
            .iter()
            .map(|o| Marked {
                mark: o["mark"].as_f64().unwrap(),
                value: o["value"].as_f64().unwrap(),
                forward: o["forward"].as_f64().unwrap(),
            })
            .collect();
        close(
            implied_discount(&options, floor),
            e["discount"].as_f64().unwrap(),
            &format!("expiry {}", e["expiry_micros"]),
        );
    }
}
