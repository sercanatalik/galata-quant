//! **The signals' arithmetic, held to the Python it replaces.**
//!
//! `testdata/signals/*.json` were written by galata-research's
//! `scripts/write_quant_signal_fixtures.py` with galata-datawatch's
//! `py/signals` interpreter (`testdata/signals/manifest.json` names the
//! pinned commit): seeded synthetic inputs, and what `gr.jumps`,
//! `gr.leadlag`, `gr.liquidity`, `gr.timeseries.realized_moments` and the
//! calculators' own statistics returned for them. Nothing recorded is in
//! them.
//!
//! A number is held to 1e-12 relative: a sum taken in another order differs
//! near 1e-15. A count, a flag, an absence and a refusal's words are held
//! exactly.

use std::path::PathBuf;

use galata_quant::{jumps, leadlag, liquidity, moments, robust};
use serde_json::Value;

const TOLERANCE: f64 = 1e-12;

fn fixture(name: &str) -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/signals")
        .join(format!("{name}.json"));
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// A float as the fixture holds it: a number, or the word for one JSON has none for.
fn float(v: &Value) -> f64 {
    match v.as_str() {
        Some("nan") => f64::NAN,
        Some("inf") => f64::INFINITY,
        Some("-inf") => f64::NEG_INFINITY,
        Some(other) => panic!("not a float: {other}"),
        None => v.as_f64().unwrap_or_else(|| panic!("not a float: {v}")),
    }
}

fn optional(v: &Value) -> Option<f64> {
    (!v.is_null()).then(|| float(v))
}

fn floats(v: &Value) -> Vec<f64> {
    v.as_array().unwrap().iter().map(float).collect()
}

fn optionals(v: &Value) -> Vec<Option<f64>> {
    v.as_array().unwrap().iter().map(optional).collect()
}

fn ints(v: &Value) -> Vec<i64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_i64().unwrap())
        .collect()
}

fn close(what: &str, ours: f64, theirs: f64) {
    if ours.is_nan() && theirs.is_nan() || ours == theirs {
        return;
    }
    let scale = ours.abs().max(theirs.abs());
    assert!(
        (ours - theirs).abs() <= TOLERANCE * scale,
        "{what}: {ours:e} against the oracle's {theirs:e} (relative {:e})",
        (ours - theirs).abs() / scale
    );
}

fn same(what: &str, ours: Option<f64>, theirs: Option<f64>) {
    match (ours, theirs) {
        (None, None) => {}
        (Some(a), Some(b)) => close(what, a, b),
        _ => panic!("{what}: {ours:?} against the oracle's {theirs:?}"),
    }
}

fn all_same(what: &str, ours: &[Option<f64>], theirs: &[Option<f64>]) {
    assert_eq!(ours.len(), theirs.len(), "{what}: lengths");
    for (k, (a, b)) in ours.iter().zip(theirs).enumerate() {
        same(&format!("{what}[{k}]"), *a, *b);
    }
}

#[test]
fn robust_centers() {
    let f = fixture("robust");
    for case in f["center"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let values = floats(&case["values"]);
        same(
            &format!("{name}: median"),
            robust::median(&values),
            optional(&case["median"]),
        );
        same(
            &format!("{name}: scaled MAD"),
            robust::location_scale(&values).map(|(_, scale)| scale),
            optional(&case["scaled_mad"]),
        );
    }
}

#[test]
fn robust_quantiles_by_nearest_rank() {
    let f = fixture("robust");
    for case in f["quantiles"].as_array().unwrap() {
        let values = floats(&case["values"]);
        let q = float(&case["q"]);
        // A value of the sample, so exactly.
        assert_eq!(
            robust::quantile_nearest(&values, q),
            optional(&case["nearest"]),
            "{} values, q = {q}",
            values.len()
        );
    }
}

#[test]
fn robust_weighted() {
    let f = fixture("robust");
    for case in f["weighted"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let (values, weights) = (floats(&case["values"]), ints(&case["weights"]));
        close(
            &format!("{name}: mean"),
            robust::weighted_mean(&values, &weights),
            float(&case["mean"]),
        );
        same(
            &format!("{name}: winsorised mean"),
            robust::winsorised_mean(&values, &weights, 0.01, 0.99),
            optional(&case["winsorised_mean"]),
        );
        assert_eq!(
            robust::share_quantile(&values, &weights, 0.5),
            optional(&case["share_median"]),
            "{name}: share median"
        );
        assert_eq!(
            robust::running_quantile(&values, &weights, 0.5),
            optional(&case["running_median"]),
            "{name}: running median"
        );
        assert_eq!(
            robust::running_quantile(&values, &weights, 0.1),
            optional(&case["running_p10"]),
            "{name}: running p10"
        );
    }
}

#[test]
fn realized_moments() {
    let f = fixture("moments");
    for case in f["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let found = moments::realized(
            &floats(&case["returns"]),
            case["min_n"].as_u64().unwrap() as usize,
        );
        assert_eq!(found.n as u64, case["n"].as_u64().unwrap(), "{name}: n");
        close(&format!("{name}: rv"), found.rv, float(&case["rv"]));
        same(
            &format!("{name}: skew"),
            found.skew,
            optional(&case["skew"]),
        );
        same(
            &format!("{name}: kurt"),
            found.kurt,
            optional(&case["kurt"]),
        );
    }
}

#[test]
fn jump_ratios_thresholds_and_intensities() {
    let f = fixture("jumps");
    for case in f["ratios"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        match jumps::ratio(&floats(&case["returns"])) {
            Ok(found) => {
                let ok = &case["ok"];
                for (key, ours) in [
                    ("rv", found.rv),
                    ("bv", found.bv),
                    ("tq", found.tq),
                    ("rj", found.rj),
                    ("share", found.share),
                    ("z", found.z),
                ] {
                    close(&format!("{name}: {key}"), ours, float(&ok[key]));
                }
            }
            Err(refused) => assert_eq!(refused.reason, case["refused"].as_str().unwrap(), "{name}"),
        }
    }
    for case in f["thresholds"].as_array().unwrap() {
        let (n, alpha) = (case["n"].as_u64().unwrap() as usize, float(&case["alpha"]));
        match jumps::gumbel_threshold(n, alpha) {
            Ok(found) => close(
                &format!("threshold({n}, {alpha})"),
                found,
                float(&case["ok"]),
            ),
            Err(refused) => assert_eq!(refused.reason, case["refused"].as_str().unwrap()),
        }
    }
    for case in f["intensities"].as_array().unwrap() {
        close(
            "intensity",
            jumps::intensity(
                &ints(&case["times"]),
                case["asof"].as_i64().unwrap(),
                case["tau"].as_i64().unwrap(),
            ),
            float(&case["value"]),
        );
    }
}

#[test]
fn periodicity_and_lee_mykland() {
    let f = fixture("jumps");
    for case in f["judgements"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let (ts, close_ts) = (ints(&case["ts"]), ints(&case["close_ts"]));
        let returns = optionals(&case["returns"]);
        let fit = ints(&case["fit"]);
        let slot = case["slot_minutes"].as_u64().unwrap() as u32;
        // Five-minute bars: 288 in a day.
        let factors = jumps::periodicity(
            &ts,
            &close_ts,
            &returns,
            slot,
            288.0,
            Some((fit[0], fit[1])),
        );
        let theirs = case["factors"].as_array().unwrap();
        assert_eq!(factors.len(), theirs.len(), "{name}: slots");
        for (ours, theirs) in factors.iter().zip(theirs) {
            assert_eq!(
                u64::from(ours.slot),
                theirs["slot"].as_u64().unwrap(),
                "{name}"
            );
            assert_eq!(
                ours.n as u64,
                theirs["n"].as_u64().unwrap(),
                "{name}: slot {}",
                ours.slot
            );
            close(
                &format!("{name}: factor of slot {}", ours.slot),
                ours.factor,
                float(&theirs["factor"]),
            );
        }
        let by_row: Vec<Option<f64>> = ts
            .iter()
            .map(|t| {
                let s = jumps::slot_of(*t, slot);
                factors.iter().find(|f| f.slot == s).map(|f| f.factor)
            })
            .collect();
        let judged = jumps::lee_mykland(
            &returns,
            Some(&by_row),
            jumps::window(288),
            288,
            float(&case["alpha"]),
        )
        .unwrap();
        close(
            &format!("{name}: threshold"),
            judged.threshold,
            float(&case["threshold"]),
        );
        all_same(
            &format!("{name}: sigma_local"),
            &judged.sigma_local,
            &optionals(&case["sigma_local"]),
        );
        all_same(&format!("{name}: L"), &judged.l, &optionals(&case["L"]));
        let theirs: Vec<bool> = case["jump"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_bool().unwrap())
            .collect();
        assert_eq!(judged.jump, theirs, "{name}: jumps");
    }
}

#[test]
fn hayashi_yoshida_and_its_summary() {
    let f = fixture("leadlag");
    for case in f["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let lags = ints(&case["lags_ms"]);
        let x = leadlag::ticks(&ints(&case["x_ts"]), &floats(&case["x_price"]), "x");
        let y = leadlag::ticks(&ints(&case["y_ts"]), &floats(&case["y_price"]), "y");
        let (x, y) = match (x, y) {
            (Ok(x), Ok(y)) => (x, y),
            (Err(refused), _) | (_, Err(refused)) => {
                assert_eq!(refused.reason, case["refused"].as_str().unwrap(), "{name}");
                continue;
            }
        };
        let ok = &case["ok"];
        let curve = leadlag::curve(&x, &y, &lags);
        assert_eq!(
            curve.iter().map(|p| p.lag_ms).collect::<Vec<_>>(),
            floats(&ok["lag_ms"]),
            "{name}: lags"
        );
        // A covariation is a sum of products of either sign: held against the
        // scale of the curve, not of each point, which can sit at zero.
        let scale = floats(&ok["hy"]).iter().fold(0f64, |m, v| m.max(v.abs()));
        for (k, (ours, theirs)) in curve.iter().zip(floats(&ok["hy"])).enumerate() {
            assert!(
                (ours.hy - theirs).abs() <= TOLERANCE * scale,
                "{name}: hy[{k}] {:e} against {theirs:e}",
                ours.hy
            );
        }
        for (k, (ours, theirs)) in curve.iter().zip(optionals(&ok["rho"])).enumerate() {
            match (ours.rho, theirs) {
                (None, None) => {}
                (Some(a), Some(b)) => assert!(
                    (a - b).abs() <= TOLERANCE,
                    "{name}: rho[{k}] {a:e} against {b:e}"
                ),
                other => panic!("{name}: rho[{k}] {other:?}"),
            }
        }
        let found = leadlag::summary(&curve);
        let theirs = &ok["summary"];
        assert_eq!(found.lead_ms, optional(&theirs["lead_ms"]), "{name}: lead");
        same(
            &format!("{name}: rho_lead"),
            found.rho_lead,
            optional(&theirs["rho_lead"]),
        );
        same(
            &format!("{name}: rho_0"),
            found.rho_0,
            optional(&theirs["rho_0"]),
        );
        same(&format!("{name}: llr"), found.llr, optional(&theirs["llr"]));
        assert_eq!(
            x.t.len() as u64,
            theirs["x_ticks"].as_u64().unwrap(),
            "{name}"
        );
        assert_eq!(
            y.t.len() as u64,
            theirs["y_ticks"].as_u64().unwrap(),
            "{name}"
        );
    }
}

fn buys(v: &Value) -> Vec<bool> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|a| a.as_str().unwrap() == "bid")
        .collect()
}

#[test]
fn order_flow_imbalance() {
    let f = fixture("liquidity");
    let case = &f["ofi"];
    let q = &case["quotes"];
    let found = liquidity::ofi(
        &ints(&q["ts"]),
        &floats(&q["bid_px"]),
        &floats(&q["ask_px"]),
        &floats(&q["bid_sz"]),
        &floats(&q["ask_sz"]),
        case["every_us"].as_i64().unwrap(),
        case["max_gap_us"].as_i64().unwrap(),
    );
    let theirs = &case["buckets"];
    assert_eq!(
        found.iter().map(|b| b.ts).collect::<Vec<_>>(),
        ints(&theirs["ts"])
    );
    assert_eq!(
        found
            .iter()
            .map(|b| i64::from(b.events))
            .collect::<Vec<_>>(),
        ints(&theirs["events"])
    );
    // An imbalance is a sum of sizes of either sign; held against the sizes' scale.
    let scale = floats(&theirs["depth"])
        .iter()
        .fold(0f64, |m, v| m.max(v.abs()));
    for (k, (ours, theirs)) in found.iter().zip(floats(&theirs["ofi"])).enumerate() {
        assert!(
            (ours.ofi - theirs).abs() <= TOLERANCE * scale * f64::from(ours.events),
            "ofi[{k}]: {:e} against {theirs:e}",
            ours.ofi
        );
    }
    all_same(
        "depth",
        &found.iter().map(|b| Some(b.depth)).collect::<Vec<_>>(),
        &optionals(&theirs["depth"]),
    );
    all_same(
        "return_bps",
        &found.iter().map(|b| b.return_bps).collect::<Vec<_>>(),
        &optionals(&theirs["return_bps"]),
    );
}

#[test]
fn trade_flow_and_amihud() {
    let f = fixture("liquidity");
    let t = &f["trades"];
    let (ts, price, size, buy) = (
        ints(&t["ts"]),
        floats(&t["price"]),
        floats(&t["size"]),
        buys(&t["aggressor"]),
    );
    for case in f["flows"].as_array().unwrap() {
        let every = case["every_us"].as_i64().unwrap();
        let found = liquidity::flow(&ts, &price, &size, &buy, every);
        let theirs = &case["buckets"];
        assert_eq!(
            found.iter().map(|b| b.ts).collect::<Vec<_>>(),
            ints(&theirs["ts"])
        );
        assert_eq!(
            found
                .iter()
                .map(|b| i64::from(b.trade_count))
                .collect::<Vec<_>>(),
            ints(&theirs["trade_count"])
        );
        let column = |name: &str, get: fn(&liquidity::FlowBucket) -> Option<f64>| {
            all_same(
                &format!("{every}: {name}"),
                &found.iter().map(get).collect::<Vec<_>>(),
                &optionals(&theirs[name]),
            );
        };
        column("buy_notional", |b| Some(b.buy_notional));
        column("sell_notional", |b| Some(b.sell_notional));
        column("last_price", |b| Some(b.last_price));
        column("return_bps", |b| b.return_bps);
        // A difference of two sums: held against their size.
        for (k, b) in found.iter().enumerate() {
            let size = b.buy_notional + b.sell_notional;
            let theirs_signed = float(&theirs["signed_notional"][k]);
            assert!((b.signed_notional - theirs_signed).abs() <= TOLERANCE * size);
            let theirs_imbalance = float(&theirs["imbalance"][k]);
            assert!((b.imbalance - theirs_imbalance).abs() <= TOLERANCE);
        }
        let amihud = liquidity::amihud(&found);
        same(
            &format!("{every}: amihud"),
            amihud.map(|a| a.0),
            optional(&case["amihud"]),
        );
        assert_eq!(amihud.map(|a| a.1 as u64), case["amihud_n"].as_u64());
    }
    let lone = &f["one_sided"];
    let t = &lone["trades"];
    let found = liquidity::flow(
        &ints(&t["ts"]),
        &floats(&t["price"]),
        &floats(&t["size"]),
        &buys(&t["aggressor"]),
        lone["every_us"].as_i64().unwrap(),
    );
    all_same(
        "one-sided imbalance",
        &found.iter().map(|b| Some(b.imbalance)).collect::<Vec<_>>(),
        &optionals(&lone["imbalance"]),
    );
    same(
        "one-sided amihud",
        liquidity::amihud(&found).map(|a| a.0),
        optional(&lone["amihud"]),
    );
}

#[test]
fn effective_spread_and_impact() {
    let f = fixture("liquidity");
    let (q, e) = (&f["ofi"]["quotes"], &f["effective"]);
    let mid: Vec<f64> = floats(&q["bid_px"])
        .iter()
        .zip(floats(&q["ask_px"]))
        .map(|(b, a)| (b + a) / 2.0)
        .collect();
    let trade_ts = ints(&e["trades_sorted_ts"]);
    let found = liquidity::effective(
        &trade_ts,
        &floats(&e["price"]),
        &buys(&e["aggressor"]),
        &ints(&q["ts"]),
        &mid,
        e["tolerance_us"].as_i64().unwrap(),
        e["horizon_us"].as_i64().unwrap(),
    );
    assert_eq!(
        found.iter().map(|c| c.known_ts).collect::<Vec<_>>(),
        ints(&e["known_ts"])
    );
    all_same(
        "mid",
        &found.iter().map(|c| c.mid).collect::<Vec<_>>(),
        &optionals(&e["mid"]),
    );
    // Spreads in bps are differences of prices near 100: held to 1e-9 bps.
    for (name, ours, theirs) in [
        (
            "effective_bps",
            found.iter().map(|c| c.effective_bps).collect::<Vec<_>>(),
            optionals(&e["effective_bps"]),
        ),
        (
            "impact_bps",
            found.iter().map(|c| c.impact_bps).collect::<Vec<_>>(),
            optionals(&e["impact_bps"]),
        ),
    ] {
        for (k, (a, b)) in ours.iter().zip(&theirs).enumerate() {
            match (a, b) {
                (None, None) => {}
                (Some(a), Some(b)) => {
                    assert!((a - b).abs() <= 1e-9, "{name}[{k}]: {a:e} against {b:e}")
                }
                other => panic!("{name}[{k}]: {other:?}"),
            }
        }
    }
}

#[test]
fn impact_fits() {
    let f = fixture("liquidity");
    for case in f["fits"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let found = liquidity::impact(
            &optionals(&case["x"]),
            &optionals(&case["y"]),
            case["x_name"].as_str().unwrap(),
            case["y_name"].as_str().unwrap(),
            float(&case["winsor"]),
            case["min_n"].as_u64().unwrap() as usize,
        );
        match found {
            Ok(fit) => {
                let ok = &case["ok"];
                assert_eq!(fit.n as u64, ok["n"].as_u64().unwrap(), "{name}: n");
                // A fit's figures are ratios of centred sums; 1e-9 of their own size.
                for (key, ours) in [
                    ("beta", fit.beta),
                    ("alpha", fit.alpha),
                    ("r2", fit.r2),
                    ("t", fit.t),
                ] {
                    let theirs = float(&ok[key]);
                    if ours.is_nan() && theirs.is_nan() {
                        continue;
                    }
                    assert!(
                        (ours - theirs).abs() <= 1e-9 * ours.abs().max(theirs.abs()).max(1e-12),
                        "{name}: {key} {ours:e} against {theirs:e}"
                    );
                }
            }
            Err(refused) => assert_eq!(refused.reason, case["refused"].as_str().unwrap(), "{name}"),
        }
    }
}
