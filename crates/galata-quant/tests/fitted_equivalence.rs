//! **The fitted covariance's arithmetic, held to the Python it replaces**
//! (`port-fitted-covariance-to-rust`, design D2).
//!
//! `testdata/fitted/` was written by galata-research's
//! `scripts/write_quant_fitted_fixtures.py` with galata-datawatch's
//! `py/signals` interpreter (`manifest.json` names the pinned commit and
//! arch's version): seeded synthetic series and what arch and
//! `gr.models.corr` returned for them. Nothing recorded is in them.
//!
//! Everything computed at given parameters is held at 1e-12 relative. Where
//! the likelihood's maximum lies is only checked: galata-quant's fit must
//! reach arch's log-likelihood less 1e-6 × n. Standard errors are finite
//! differences of a sum of thousands of terms, and an ulp in a term moves
//! them by about 1e-8; they are held at `STD_ERR_TOLERANCE`.

use std::path::PathBuf;

use galata_quant::corr;
use galata_quant::garch::{self, Dist, Model, Spec};
use galata_quant::regime;
use galata_quant::seasonal::{self, Obs};
use nalgebra::DMatrix;
use serde_json::Value;

const TOLERANCE: f64 = 1e-12;
const STD_ERR_TOLERANCE: f64 = 1e-5;
const FIT_SLACK_PER_OBS: f64 = 1e-6;

fn fixture(name: &str) -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/fitted")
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

fn all_close(what: &str, ours: &[f64], theirs: &[f64], tolerance: f64) {
    assert_eq!(ours.len(), theirs.len(), "{what}: lengths");
    for (i, (a, b)) in ours.iter().zip(theirs).enumerate() {
        close(&format!("{what}[{i}]"), *a, *b, tolerance);
    }
}

fn spec(case: &Value) -> Spec {
    Spec {
        model: match case["model"].as_str().unwrap() {
            "garch" => Model::Garch,
            "gjr" => Model::Gjr,
            other => panic!("{other}"),
        },
        dist: match case["dist"].as_str().unwrap() {
            "t" => Dist::StudentsT,
            "normal" => Dist::Normal,
            other => panic!("{other}"),
        },
    }
}

#[test]
fn univariate_at_given_parameters_matches_arch() {
    let f = fixture("univariate");
    for case in f["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let spec = spec(case);
        let y = floats(&case["y"]);
        let names: Vec<String> = case["names"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect();
        assert_eq!(spec.names(), names, "{name}: parameter names");
        let mean = galata_quant::sum::mean(&y);
        let resids: Vec<f64> = y.iter().map(|v| v - mean).collect();
        close(
            &format!("{name}: backcast"),
            garch::backcast(&resids),
            case["backcast"].as_f64().unwrap(),
            TOLERANCE,
        );
        let bounds = garch::variance_bounds(&resids);
        for (k, b) in case["var_bounds_first"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
        {
            let b = floats(b);
            close(
                &format!("{name}: bound {k} low"),
                bounds[k][0],
                b[0],
                TOLERANCE,
            );
            close(
                &format!("{name}: bound {k} high"),
                bounds[k][1],
                b[1],
                TOLERANCE,
            );
        }
        let n = bounds.len();
        for (k, b) in case["var_bounds_last"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
        {
            let b = floats(b);
            close(
                &format!("{name}: last bound {k} low"),
                bounds[n - 5 + k][0],
                b[0],
                TOLERANCE,
            );
            close(
                &format!("{name}: last bound {k} high"),
                bounds[n - 5 + k][1],
                b[1],
                TOLERANCE,
            );
        }
        all_close(
            &format!("{name}: start"),
            &garch::starting_values(spec, &y),
            &floats(&case["start"]),
            TOLERANCE,
        );
        let params = floats(&case["params"]);
        let at = garch::filter(spec, &params, &y);
        close(
            &format!("{name}: log-likelihood"),
            at.loglik,
            case["loglik"].as_f64().unwrap(),
            TOLERANCE,
        );
        all_close(
            &format!("{name}: terms"),
            &at.terms,
            &floats(&case["individual"]),
            TOLERANCE,
        );
        all_close(
            &format!("{name}: sigma"),
            &at.sigma,
            &floats(&case["sigma"]),
            TOLERANCE,
        );
        all_close(&format!("{name}: z"), &at.z, &floats(&case["z"]), TOLERANCE);
        close(
            &format!("{name}: forecast"),
            at.forecast,
            case["forecast"].as_f64().unwrap(),
            TOLERANCE,
        );
        let se = garch::std_errors(spec, &params, &y).unwrap();
        all_close(
            &format!("{name}: standard errors"),
            &se,
            &floats(&case["std_err"]),
            STD_ERR_TOLERANCE,
        );
    }
}

#[test]
fn univariate_fit_reaches_archs_likelihood() {
    let f = fixture("univariate");
    for case in f["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let spec = spec(case);
        let y = floats(&case["y"]);
        let theirs = case["loglik"].as_f64().unwrap();
        let fit = garch::fit(spec, &y, 500).unwrap();
        let margin = fit.at.loglik - theirs;
        eprintln!(
            "{name}: galata-quant {:.9} arch {theirs:.9} margin {margin:+.3e} converged {} params {:?}",
            fit.at.loglik, fit.converged, fit.params
        );
        assert!(
            margin >= -FIT_SLACK_PER_OBS * y.len() as f64,
            "{name}: galata-quant's fit {:.9} is below arch's {theirs:.9} by more than 1e-6 x n",
            fit.at.loglik
        );
    }
}

#[test]
fn a_fit_is_bit_identical_when_repeated() {
    let f = fixture("univariate");
    let case = &f["cases"][1];
    let y = floats(&case["y"]);
    let a = garch::fit(spec(case), &y, 500).unwrap();
    let b = garch::fit(spec(case), &y, 500).unwrap();
    for (x, z) in a.params.iter().zip(&b.params) {
        assert_eq!(x.to_bits(), z.to_bits());
    }
    assert_eq!(a.at.loglik.to_bits(), b.at.loglik.to_bits());
    for (x, z) in a.std_err.iter().zip(&b.std_err) {
        assert_eq!(x.to_bits(), z.to_bits());
    }
}

#[test]
fn too_few_returns_are_refused_in_researchs_words() {
    let f = fixture("univariate");
    let short = &f["short"];
    let y = vec![0.1; short["n"].as_u64().unwrap() as usize];
    let e = garch::fit(
        Spec {
            model: Model::Garch,
            dist: Dist::StudentsT,
        },
        &y,
        short["min_obs"].as_u64().unwrap() as usize,
    )
    .unwrap_err();
    assert_eq!(e.reason, short["refused"].as_str().unwrap());
}

fn matrix(v: &Value) -> DMatrix<f64> {
    let rows: Vec<Vec<f64>> = v.as_array().unwrap().iter().map(floats).collect();
    DMatrix::from_fn(rows.len(), rows[0].len(), |i, j| rows[i][j])
}

fn matrix_close(what: &str, ours: &DMatrix<f64>, theirs: &DMatrix<f64>, tolerance: f64) {
    assert_eq!(ours.shape(), theirs.shape(), "{what}: shape");
    for i in 0..ours.nrows() {
        for j in 0..ours.ncols() {
            close(
                &format!("{what}[{i},{j}]"),
                ours[(i, j)],
                theirs[(i, j)],
                tolerance,
            );
        }
    }
}

#[test]
fn the_correlation_step_matches_research() {
    let f = fixture("correlation");
    let z = matrix(&f["z"]);
    let c = corr::ccc(&z).unwrap();
    matrix_close("CCC Q-bar", &c.qbar, &matrix(&f["ccc"]["qbar"]), TOLERANCE);
    matrix_close("CCC R-bar", &c.rbar, &matrix(&f["ccc"]["rbar"]), TOLERANCE);
    close(
        "CCC likelihood",
        corr::dcc_loglik(&z, 0.0, 0.0, &c.qbar),
        f["ccc"]["loglik"].as_f64().unwrap(),
        TOLERANCE,
    );
    let path = corr::dcc_path(&z, 0.0, 0.0, &c.qbar);
    matrix_close(
        "CCC R after the last",
        path.last().unwrap(),
        &matrix(&f["ccc"]["r_last"]),
        TOLERANCE,
    );
    let at = &f["dcc_at"];
    let (a, b) = (at["a"].as_f64().unwrap(), at["b"].as_f64().unwrap());
    close(
        "DCC likelihood at (a, b)",
        corr::dcc_loglik(&z, a, b, &c.qbar),
        at["loglik"].as_f64().unwrap(),
        TOLERANCE,
    );
    let path = corr::dcc_path(&z, a, b, &c.qbar);
    matrix_close("DCC R1", &path[1], &matrix(&at["r_first"]), TOLERANCE);
    matrix_close(
        "DCC R after the last",
        path.last().unwrap(),
        &matrix(&at["r_last"]),
        TOLERANCE,
    );
    let s = &f["sigma"];
    let d = floats(&s["d"]);
    let factors = floats(&s["factors"]);
    let r = matrix(&s["r"]);
    matrix_close(
        "sigma",
        &corr::sigma(&d, &r, None),
        &matrix(&s["sigma"]),
        TOLERANCE,
    );
    matrix_close(
        "sigma, seasoned",
        &corr::sigma(&d, &r, Some(&factors)),
        &matrix(&s["seasoned"]),
        TOLERANCE,
    );
}

#[test]
fn the_dcc_fit_reaches_researchs_likelihood() {
    let f = fixture("correlation");
    let z = matrix(&f["z"]);
    let fit = corr::dcc(&z).unwrap();
    let theirs = f["dcc_fit"]["loglik"].as_f64().unwrap();
    eprintln!(
        "DCC: galata-quant a {} b {} ll {} research a {} b {} ll {theirs}",
        fit.a, fit.b, fit.loglik, f["dcc_fit"]["a"], f["dcc_fit"]["b"]
    );
    assert!(fit.loglik >= theirs - FIT_SLACK_PER_OBS * z.nrows() as f64);
}

#[test]
fn seasonal_factors_match_research() {
    let f = fixture("seasonal");
    let names = vec!["AAA".to_string(), "BBB".to_string()];
    let index = |t: &str| names.iter().position(|n| n == t).unwrap();
    let obs: Vec<Obs> = f["returns"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| Obs {
            ticker: index(r["ticker"].as_str().unwrap()),
            ts: r["ts"].as_i64().unwrap(),
            close_ts: r["close_ts"].as_i64().unwrap(),
            value: r["return"].as_f64().unwrap(),
        })
        .collect();
    let start = obs.iter().map(|o| o.ts).min().unwrap();
    let factors =
        seasonal::hour_of_day(&obs, &names, start, f["fit_end"].as_i64().unwrap()).unwrap();
    let theirs = f["factors"].as_array().unwrap();
    assert_eq!(factors.cells.len(), theirs.len(), "cells");
    for c in theirs {
        let key = (
            index(c["ticker"].as_str().unwrap()),
            c["weekday"].as_u64().unwrap() as u8,
            c["hour"].as_u64().unwrap() as u8,
        );
        let ours = factors
            .cells
            .get(&key)
            .unwrap_or_else(|| panic!("no cell {key:?}"));
        assert_eq!(ours.n as u64, c["n"].as_u64().unwrap(), "{key:?}: n");
        close(
            &format!("factor {key:?}"),
            ours.factor,
            c["factor"].as_f64().unwrap(),
            TOLERANCE,
        );
    }
    // Research's order: by ticker, then time.
    let mut sorted = obs.clone();
    sorted.sort_by_key(|o| (o.ticker, o.ts));
    let ours = factors.deseasonalise(&sorted, &names).unwrap();
    all_close(
        "deseasonalised",
        &ours,
        &floats(&f["deseasonalized"]),
        TOLERANCE,
    );
    // BBB never trades at 22:00: a return there has no factor.
    let shut = Obs {
        ticker: 1,
        ts: 1_772_409_600_000_000 + 22 * 3_600_000_000,
        close_ts: 1_772_409_600_000_000 + 23 * 3_600_000_000,
        value: 0.001,
    };
    let e = factors.deseasonalise(&[shut], &names).unwrap_err();
    assert_eq!(e.reason, f["shut_hour_refused"].as_str().unwrap());
    assert!(factors.target(1, shut.ts).is_err());
}

#[test]
fn the_constancy_test_matches_research() {
    let f = fixture("regime");
    let c = &f["constancy"];
    let ours = regime::constancy(
        &matrix(&c["z"]),
        &matrix(&c["rbar"]),
        c["lags"].as_u64().unwrap() as usize,
    )
    .unwrap();
    close(
        "constancy statistic",
        ours.statistic,
        c["statistic"].as_f64().unwrap(),
        TOLERANCE,
    );
    close(
        "constancy p",
        ours.p_value,
        c["p_value"].as_f64().unwrap(),
        TOLERANCE,
    );
    assert_eq!(ours.n as u64, c["n"].as_u64().unwrap());
    let z = matrix(&c["z"]);
    let short = z.rows(0, 6).into_owned();
    let e = regime::constancy(&short, &matrix(&c["rbar"]), 5).unwrap_err();
    assert_eq!(e.reason, f["constancy_short"]["refused"].as_str().unwrap());
}

#[test]
fn the_monitor_matches_research_at_a_given_critical_value() {
    let f = fixture("regime");
    let names = ["A", "B", "C"];
    for case in f["monitor"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let z = matrix(&case["z"]);
        let ours = regime::monitor(
            &z,
            case["m"].as_u64().unwrap() as usize,
            1.5,
            0.25,
            case["critical"].as_f64().unwrap(),
        )
        .unwrap();
        assert_eq!(
            ours.alarm,
            case["alarm"].as_bool().unwrap(),
            "{name}: alarm"
        );
        assert_eq!(
            ours.first.map(|v| v as u64),
            case["first"].as_u64(),
            "{name}: first"
        );
        assert_eq!(
            ours.change.map(|v| v as u64),
            case["change"].as_u64(),
            "{name}: change"
        );
        assert_eq!(ours.k as u64, case["k"].as_u64().unwrap(), "{name}: k");
        let pair = ours
            .pair
            .map(|(i, j)| vec![names[i].to_string(), names[j].to_string()]);
        let theirs: Option<Vec<String>> = case["pair"]
            .as_array()
            .map(|p| p.iter().map(|v| v.as_str().unwrap().to_string()).collect());
        assert_eq!(pair, theirs, "{name}: pair");
        close(
            &format!("{name}: ratio"),
            ours.ratio,
            case["ratio"].as_f64().unwrap(),
            TOLERANCE,
        );
        for (k, p) in case["pairs"].as_array().unwrap().iter().enumerate() {
            let ((i, j), v) = ours.pairs[k];
            assert_eq!(
                (names[i], names[j]),
                (p[0].as_str().unwrap(), p[1].as_str().unwrap())
            );
            close(
                &format!("{name}: pair {k}"),
                v,
                p[2].as_f64().unwrap(),
                TOLERANCE,
            );
        }
    }
    let c = matrix(&f["constancy"]["z"]);
    let e = regime::monitor(&c, 400, 1.5, 0.25, 3.0).unwrap_err();
    assert_eq!(e.reason, f["monitor_short"]["refused"].as_str().unwrap());
}

#[test]
fn the_critical_value_is_within_monte_carlo_error_of_researchs() {
    let f = fixture("regime");
    let c = &f["critical"];
    let ours = regime::monitor_critical(
        c["alpha"].as_f64().unwrap(),
        c["T"].as_f64().unwrap(),
        c["gamma"].as_f64().unwrap(),
        20_000,
        10_000,
        0,
    )
    .unwrap();
    let (theirs, sd) = (c["seed0"].as_f64().unwrap(), c["sd"].as_f64().unwrap());
    eprintln!("critical: galata-quant {ours} research {theirs} (Monte Carlo s.d. {sd})");
    assert!(
        (ours - theirs).abs() <= 3.0 * sd,
        "{ours} against {theirs}, more than three standard errors ({sd}) apart"
    );
}

#[test]
fn filtered_historical_simulation_matches_py_signals() {
    let f = fixture("regime");
    let t = &f["fhs"];
    let sd = t["sigma"].as_f64().unwrap();
    let ours = regime::fhs(&floats(&t["z"]), sd * sd, 1000).unwrap();
    close("sigma", ours.sigma_next, sd, TOLERANCE);
    close(
        "VaR 99",
        ours.var_99,
        t["var_99"].as_f64().unwrap(),
        TOLERANCE,
    );
    close(
        "VaR 97.5",
        ours.var_975,
        t["var_975"].as_f64().unwrap(),
        TOLERANCE,
    );
    close(
        "ES 97.5",
        ours.es_975,
        t["es_975"].as_f64().unwrap(),
        TOLERANCE,
    );
    close(
        "ES / VaR",
        ours.es_to_var.unwrap(),
        t["es_to_var"].as_f64().unwrap(),
        TOLERANCE,
    );
}

#[test]
fn forecasts_after_the_fit_match_arch() {
    let f = fixture("univariate");
    for w in f["walks"].as_array().unwrap() {
        let name = w["name"].as_str().unwrap();
        let y = floats(&w["y"]);
        let fit_len = w["fit_len"].as_u64().unwrap() as usize;
        let ours = garch::forecasts(spec(w), &floats(&w["params"]), fit_len, &y);
        all_close(
            &format!("{name}: forecasts after the fit"),
            &ours,
            &floats(&w["forecasts"]),
            TOLERANCE,
        );
    }
}
