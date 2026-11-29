//! **Held to the previous reference implementation, and to the venue**
//! (`add-option-pricing`, design D5).
//!
//! - `testdata/option/reference-grid.json`: the previous reference
//!   implementation's value (× D) and its automatic-differentiation greeks in
//!   Derive's units, over both rights and a grid of moneyness, expiry,
//!   volatility and discount, with the limits. Held to 1e-12 relative on value
//!   and 1e-10 on greeks. A greek may instead be within 1e-30 of its natural
//!   scale (delta 1, gamma 1/F, vega F/100, theta F/365): beyond |d1| ≈ 18 the
//!   previous reference implementation's AD greeks drift to 3.4e-10 relative,
//!   on figures under 1e-73 of that scale, where a 50-digit evaluation puts
//!   this crate within 4e-13.
//! - `testdata/option/derive-slice.json`: public Derive tickers. Each option
//!   is valued from the venue's forward, strike, implied volatility and time
//!   from the tick to its stated expiry, and held to the venue's mark (at the
//!   discount its expiry's marks imply) and greeks within the slice's stated
//!   atol + rtol. This pins conventions, not arithmetic.
//!
//! A failure names the fixture row.

use std::path::PathBuf;

use galata_quant::option::{Priced, Right, black76};
use serde_json::Value;

fn fixture(name: &str) -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/option")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap()
}

fn num(row: &Value, key: &str) -> f64 {
    row[key]
        .as_f64()
        .unwrap_or_else(|| panic!("{key} in {row}"))
}

fn right(row: &Value) -> Right {
    match row["right"].as_str() {
        Some("C") => Right::Call,
        Some("P") => Right::Put,
        other => panic!("right {other:?} in {row}"),
    }
}

/// Relative agreement, with a floor so that a figure the oracle states as
/// zero (or as an underflowed few ulps) is held absolutely at that floor.
fn within(got: f64, want: f64, rel: f64) -> bool {
    (got - want).abs() <= rel * want.abs().max(1e-300) || (got - want).abs() <= 1e-290
}

fn figures(p: &Priced) -> [(&'static str, f64); 5] {
    [
        ("value", p.value),
        ("delta", p.delta),
        ("gamma", p.gamma),
        ("vega", p.vega),
        ("theta", p.theta),
    ]
}

#[test]
fn the_reference_grid() {
    let doc = fixture("reference-grid.json");
    let rows = doc["rows"].as_array().unwrap();
    assert!(rows.len() > 1000, "{} rows", rows.len());
    let mut failures = Vec::new();
    for (i, row) in rows.iter().enumerate() {
        let p = black76(
            right(row),
            num(row, "forward"),
            num(row, "strike"),
            num(row, "expiry"),
            num(row, "vol"),
            num(row, "discount"),
        )
        .unwrap_or_else(|e| panic!("row {i} refused: {e}: {row}"));
        let f = num(row, "forward");
        for (key, got) in figures(&p) {
            let (rel, scale) = match key {
                "value" => (1e-12, 0.0),
                "delta" => (1e-10, 1.0),
                "gamma" => (1e-10, 1.0 / f),
                "vega" => (1e-10, f / 100.0),
                "theta" => (1e-10, f / 365.0),
                _ => unreachable!(),
            };
            let want = num(row, key);
            if !within(got, want, rel) && (got - want).abs() > 1e-30 * scale {
                failures.push(format!(
                    "row {i} {key}: ours {got:e}, previous reference {want:e}, rel {:e}: {row}",
                    ((got - want) / want).abs()
                ));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {} rows off the previous reference implementation:\n{}",
        failures.len(),
        rows.len(),
        failures.join("\n")
    );
}

#[test]
fn the_venues_recorded_ticks() {
    let doc = fixture("derive-slice.json");
    let rows = doc["rows"].as_array().unwrap();
    let rtol = num(&doc["tolerance"], "relative");
    let atol = &doc["tolerance"]["absolute"];
    let mut failures = Vec::new();
    for row in rows {
        let name = row["instrument"].as_str().unwrap();
        let expiry_unix = row["expiry_unix"].as_i64().unwrap();
        let tick_ms = row["tick_ms"].as_i64().unwrap();
        let years = (expiry_unix as f64 - tick_ms as f64 / 1000.0) / (365.0 * 86_400.0);
        let discount = num(&doc["discount_implied_by_marks"], &expiry_unix.to_string());
        let p = black76(
            right(row),
            num(row, "forward"),
            num(row, "strike"),
            years,
            num(row, "iv"),
            discount,
        )
        .unwrap_or_else(|e| panic!("{name} refused: {e}"));
        for (key, venue_key) in [
            ("value", "mark"),
            ("delta", "delta"),
            ("gamma", "gamma"),
            ("vega", "vega"),
            ("theta", "theta"),
        ] {
            let got = figures(&p).iter().find(|f| f.0 == key).unwrap().1;
            let want = num(row, venue_key);
            let tol = num(atol, venue_key) + rtol * want.abs();
            if (got - want).abs() > tol {
                failures.push(format!(
                    "{name} {venue_key}: ours {got}, venue {want}, off {:e} > {tol:e}",
                    (got - want).abs()
                ));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} figures off the venue:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn a_wrong_convention_is_caught() {
    // Greeks multiplied by the discount factor, as a pricer that took the
    // venue's greeks for the discounted price's would state them, fail on the
    // three-month options (spec: The figures reproduce the venue's).
    let doc = fixture("derive-slice.json");
    let rtol = num(&doc["tolerance"], "relative");
    let atol = num(&doc["tolerance"]["absolute"], "delta");
    let caught = doc["rows"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|row| row["instrument"].as_str().unwrap().contains("-20270226-"))
        .filter(|row| {
            let e = row["expiry_unix"].as_i64().unwrap();
            let years =
                (e as f64 - row["tick_ms"].as_i64().unwrap() as f64 / 1000.0) / (365.0 * 86_400.0);
            let d = num(&doc["discount_implied_by_marks"], &e.to_string());
            let p = black76(
                right(row),
                num(row, "forward"),
                num(row, "strike"),
                years,
                num(row, "iv"),
                1.0,
            )
            .unwrap();
            let want = num(row, "delta");
            (d * p.delta - want).abs() > atol + rtol * want.abs()
        })
        .count();
    assert!(
        caught > 0,
        "a discounted delta passed every three-month option"
    );
}
