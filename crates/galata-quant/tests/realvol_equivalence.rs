//! **The realized-variance forecast, held to the Python it replaces**
//! (`port-realvol-to-rust`, D3).
//!
//! `testdata/signals/realized.json` and `har.json` were written by
//! galata-research's `scripts/write_quant_signal_fixtures.py` with
//! galata-datawatch's `py/signals` interpreter (`manifest.json` names the
//! pinned commit): seeded synthetic bars and days, and what
//! `gr.timeseries.realized_from` and `gr.models.vol.har` returned for them.
//! Nothing recorded is in them.
//!
//! A realized measure and QLIKE are sums: 1e-12 relative. A forecast comes
//! from another least-squares solver than the oracle's, and the two agree to
//! about the design's condition number times machine precision. Each case
//! states the largest condition number of the designs it fits, as they are
//! and with each column scaled to unit length. The first is near 1e7 and is
//! mostly units (an intercept of 1 beside an RV near 1e-4); the second is
//! near 20. A case's forecasts are held to 100 times the second times ε, no
//! tighter than 1e-12 and never looser than 1e-8.
//! A count, a flag, an absence and a refusal's words are held exactly.

use std::path::PathBuf;

use galata_quant::har::{self, Model};
use galata_quant::{matrix, realized};
use serde_json::Value;

const TOLERANCE: f64 = 1e-12;
const LOOSEST: f64 = 1e-8;

fn fixture(name: &str) -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/signals")
        .join(format!("{name}.json"));
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn floats(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

fn relative(ours: f64, theirs: f64) -> f64 {
    if ours == theirs {
        return 0.0;
    }
    (ours - theirs).abs() / ours.abs().max(theirs.abs())
}

fn close(what: &str, ours: f64, theirs: f64, tolerance: f64) {
    assert!(
        relative(ours, theirs) <= tolerance,
        "{what}: {ours:e} against the oracle's {theirs:e} (relative {:e}, allowed {tolerance:e})",
        relative(ours, theirs)
    );
}

#[test]
fn realized_measures_match_the_oracle() {
    let f = fixture("realized");
    let (mut whole, mut short) = (0, 0);
    for b in f["buckets"].as_array().unwrap() {
        let returns = floats(&b["returns"]);
        let expected = b["expected"].as_u64().unwrap() as usize;
        let ours = realized::bucket(&returns, expected);
        assert_eq!(ours.n as u64, b["n"].as_u64().unwrap());
        let what = format!("the bucket at {}", b["ts"]);
        match ours.measures {
            None => {
                short += 1;
                for name in ["rv", "rs_plus", "rs_minus", "rq"] {
                    assert!(b[name].is_null(), "{what}: the oracle has {name}");
                }
            }
            Some(m) => {
                whole += 1;
                for (name, value) in [
                    ("rv", m.rv),
                    ("rs_plus", m.rs_plus),
                    ("rs_minus", m.rs_minus),
                    ("rq", m.rq),
                ] {
                    close(
                        &format!("{what}: {name}"),
                        value,
                        b[name].as_f64().unwrap(),
                        TOLERANCE,
                    );
                }
            }
        }
    }
    // A day with a bar missing, a day that ends early, and whole ones, one of
    // them of equal returns (no negative semivariance).
    assert!(whole >= 3 && short >= 3, "{whole} whole, {short} short");
    assert!(
        f["buckets"]
            .as_array()
            .unwrap()
            .iter()
            .any(|b| b["rs_minus"].as_f64() == Some(0.0) && b["rv"].as_f64().unwrap() > 0.0)
    );
}

#[test]
fn har_walks_match_the_oracle() {
    let f = fixture("har");
    let (mut walked, mut refused, mut filtered, mut worst) = (0, 0, 0, 0.0f64);
    for case in f["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let model = Model::named(case["model"].as_str().unwrap()).unwrap();
        let rv = floats(&case["rv"]);
        let rq = floats(&case["rq"]);
        let horizons: Vec<usize> = floats(&case["horizons"])
            .iter()
            .map(|h| *h as usize)
            .collect();
        let lags = floats(&case["lags"]);
        let ours = har::walk(
            model,
            &rv,
            &rq,
            case["first"].as_u64().unwrap() as usize,
            &horizons,
            [lags[0] as usize, lags[1] as usize, lags[2] as usize],
            case["min_obs"].as_u64().unwrap() as usize,
        );
        if let Some(why) = case["refused"].as_str() {
            refused += 1;
            assert_eq!(ours.unwrap_err().reason, why, "{name}");
            continue;
        }
        let ours = ours.unwrap_or_else(|e| panic!("{name}: refused, {e}"));
        let theirs = case["ok"].as_array().unwrap();
        assert_eq!(ours.len(), theirs.len(), "{name}: rows");
        let condition = case["condition_scaled"].as_f64().unwrap();
        let tolerance = (100.0 * condition * f64::EPSILON).max(TOLERANCE);
        assert!(
            tolerance <= LOOSEST,
            "{name}: a condition number of {condition:e} asks for {tolerance:e}, looser than {LOOSEST:e}"
        );
        // The oracle's condition numbers are numpy's; ours of the same design agree.
        let first = case["first"].as_u64().unwrap() as usize;
        let lags = [lags[0] as usize, lags[1] as usize, lags[2] as usize];
        let (mut raw, mut scaled) = (0.0f64, 0.0f64);
        for origin in first..rv.len() {
            for h in &horizons {
                let x = har::training_design(model, &rv, &rq, origin, *h, lags).unwrap();
                raw = raw.max(matrix::condition(&x));
                scaled = scaled.max(matrix::condition_scaled(&x));
            }
        }
        close(
            &format!("{name}: condition"),
            raw,
            case["condition"].as_f64().unwrap(),
            1e-6,
        );
        close(
            &format!("{name}: scaled condition"),
            scaled,
            condition,
            1e-9,
        );
        for (o, t) in ours.iter().zip(theirs) {
            let what = format!("{name}: origin {} h {}", o.origin, o.h);
            assert_eq!(o.origin as u64, t["origin"].as_u64().unwrap(), "{what}");
            assert_eq!(o.h as u64, t["h"].as_u64().unwrap(), "{what}");
            assert_eq!(
                o.filtered,
                t["filtered"].as_bool().unwrap(),
                "{what}: filtered"
            );
            let (v, c) = (
                t["variance"].as_f64().unwrap(),
                t["cum_variance"].as_f64().unwrap(),
            );
            close(&format!("{what}: variance"), o.variance, v, tolerance);
            close(
                &format!("{what}: cum_variance"),
                o.cum_variance,
                c,
                tolerance,
            );
            worst = worst
                .max(relative(o.variance, v))
                .max(relative(o.cum_variance, c));
            filtered += o.filtered as usize;
        }
        walked += 1;
    }
    assert!(
        walked >= 6 && refused >= 2 && filtered >= 2,
        "{walked} walks, {refused} refusals, {filtered} filtered"
    );
    println!("har: the largest relative difference from the oracle is {worst:e}");
}

#[test]
fn qlike_matches_the_oracle() {
    let f = fixture("har");
    let q = &f["qlike"];
    let ours = har::qlike(&floats(&q["forecast"]), &floats(&q["realized"])).unwrap();
    close("qlike", ours, q["value"].as_f64().unwrap(), TOLERANCE);
}
