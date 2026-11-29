//! **Held to the oracle**: galata-research's Python, on recorded data.
//!
//! `testdata/*.json` were written by galata-research's
//! `scripts/write_quant_fixtures.py` from the record (see
//! `testdata/manifest.json`): long log returns, and the Python's joint sample,
//! EWMA series (sampled) and derived figures on them. Each is held here to
//! 1e-10 relative, the tolerance `quant-library` states for slice 1.

use std::path::PathBuf;

use galata_quant::{ewma, joint, matrix};
use nalgebra::DMatrix;
use serde_json::Value;

const TOLERANCE: f64 = 1e-10;

fn fixtures() -> Vec<Value> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../testdata");
    let manifest: Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("manifest.json")).unwrap()).unwrap();
    manifest["fixtures"]
        .as_object()
        .unwrap()
        .keys()
        // The option fixtures have their own shape and test
        // (`option_equivalence.rs`).
        .filter(|name| !name.starts_with("option/"))
        .map(|name| {
            serde_json::from_str(
                &std::fs::read_to_string(dir.join(format!("{name}.json"))).unwrap(),
            )
            .unwrap()
        })
        .collect()
}

fn floats(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

fn ints(v: &Value) -> Vec<i64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_i64().unwrap())
        .collect()
}

fn close(what: &str, ours: f64, theirs: f64) {
    let scale = ours.abs().max(theirs.abs());
    assert!(
        (ours - theirs).abs() <= TOLERANCE * scale,
        "{what}: {ours:e} against the oracle's {theirs:e} (relative {:e})",
        (ours - theirs).abs() / scale
    );
}

fn square(v: &Value, n: usize) -> DMatrix<f64> {
    DMatrix::from_row_slice(n, n, &floats(v))
}

fn ours(f: &Value) -> joint::Joint {
    let input = &f["input"];
    let names: Vec<String> = input["tickers"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t.as_str().unwrap().to_string())
        .collect();
    let ticker: Vec<String> = ints(&input["ticker"])
        .iter()
        .map(|i| names[*i as usize].clone())
        .collect();
    let missing: Vec<bool> = input["missing"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m.as_bool().unwrap())
        .collect();
    let value: Vec<Option<f64>> = floats(&input["value"])
        .into_iter()
        .zip(missing)
        .map(|(v, m)| (!m).then_some(v))
        .collect();
    joint::joint(
        &ticker,
        &ints(&input["ts"]),
        &ints(&input["close_ts"]),
        &value,
    )
    .unwrap()
}

#[test]
fn the_joint_sample_is_researchs() {
    for f in fixtures() {
        let name = f["name"].as_str().unwrap();
        let j = ours(&f);
        let theirs = &f["joint"];
        assert_eq!(
            j.youngest,
            theirs["youngest"].as_str().unwrap(),
            "{name}: youngest"
        );
        assert_eq!(j.ts, ints(&theirs["ts"]), "{name}: the rows kept");
        let gaps: Vec<bool> = theirs["after_gap"]
            .as_array()
            .unwrap()
            .iter()
            .map(|b| b.as_bool().unwrap())
            .collect();
        assert_eq!(j.after_gap, gaps, "{name}: after_gap");
        // The values are the inputs, moved: exactly equal.
        assert_eq!(j.values, floats(&theirs["values"]), "{name}: values");
    }
}

#[test]
fn the_ewma_is_researchs() {
    for f in fixtures() {
        let name = f["name"].as_str().unwrap();
        let j = ours(&f);
        let theirs = &f["ewma"];
        let fit = ewma::ewma(&j, f["lam"].as_f64().unwrap(), None).unwrap();
        assert_eq!(
            fit.warmup as u64,
            theirs["warmup"].as_u64().unwrap(),
            "{name}: warmup"
        );
        assert_eq!(
            fit.nobs as u64,
            theirs["nobs"].as_u64().unwrap(),
            "{name}: nobs"
        );
        assert_eq!(
            fit.sigma.len() as u64,
            theirs["rows"].as_u64().unwrap(),
            "{name}: rows"
        );
        assert_eq!(
            fit.ts[0],
            theirs["first_ts"].as_i64().unwrap(),
            "{name}: first row"
        );
        let pairs: Vec<(usize, usize)> = theirs["pairs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| {
                (
                    p[0].as_u64().unwrap() as usize,
                    p[1].as_u64().unwrap() as usize,
                )
            })
            .collect();
        let mut checked = 0;
        for row in theirs["sampled"].as_array().unwrap() {
            let k = row["row"].as_u64().unwrap() as usize;
            let rho = ewma::correlation(&fit.sigma[k]);
            for ((i, jj), (c, r)) in pairs.iter().zip(
                floats(&row["covariance"])
                    .into_iter()
                    .zip(floats(&row["correlation"])),
            ) {
                close(
                    &format!("{name}: Σ[{k}][{i},{jj}]"),
                    fit.sigma[k][(*i, *jj)],
                    c,
                );
                close(&format!("{name}: ρ[{k}][{i},{jj}]"), rho[(*i, *jj)], r);
                checked += 2;
            }
        }
        assert!(checked > 500, "{name}: only {checked} elements compared");
    }
}

#[test]
fn the_derived_figures_are_the_signals_matrix() {
    for f in fixtures() {
        let name = f["name"].as_str().unwrap();
        let j = ours(&f);
        let n = j.width();
        let (last, before) = (
            square(&f["ewma"]["sigma_last"], n),
            square(&f["ewma"]["sigma_before_last"], n),
        );
        let theirs = &f["derived"];

        let betas = matrix::beta(&last, &j.tickers, "BTC").unwrap();
        let expected = theirs["beta"].as_array().unwrap();
        assert_eq!(betas.len(), expected.len(), "{name}: beta rows");
        for ((t, b, idio), e) in betas.iter().zip(expected) {
            assert_eq!(t, e[0].as_str().unwrap(), "{name}: beta order");
            close(&format!("{name}: beta {t}"), *b, e[1].as_f64().unwrap());
            close(
                &format!("{name}: idiosyncratic {t}"),
                *idio,
                e[2].as_f64().unwrap(),
            );
        }

        let (cov_ar, cor_ar) = matrix::absorption(&last, 1).unwrap();
        let ab = floats(&theirs["absorption"]);
        close(&format!("{name}: covariance_ar"), cov_ar, ab[0]);
        close(&format!("{name}: correlation_ar"), cor_ar, ab[1]);

        let y = j.row(j.rows() - 1);
        close(
            &format!("{name}: mahalanobis"),
            matrix::mahalanobis(y, &before).unwrap(),
            theirs["mahalanobis"].as_f64().unwrap(),
        );
        let s = matrix::surprise(y, &before).unwrap();
        let e = &theirs["surprise"];
        close(
            &format!("{name}: surprise d"),
            s.mahalanobis,
            e["mahalanobis"].as_f64().unwrap(),
        );
        close(
            &format!("{name}: χ² percentile"),
            s.chi2_percentile,
            e["chi2_percentile"].as_f64().unwrap(),
        );
        close(
            &format!("{name}: magnitude"),
            s.magnitude_surprise,
            e["magnitude_surprise"].as_f64().unwrap(),
        );
        close(
            &format!("{name}: correlation surprise"),
            s.correlation_surprise.unwrap(),
            e["correlation_surprise"].as_f64().unwrap(),
        );

        let (turb, pct) = matrix::turbulence(&j.values, j.rows(), n).unwrap();
        let tu = floats(&theirs["turbulence"]);
        close(&format!("{name}: turbulence"), turb, tu[0]);
        assert_eq!(pct, tu[1], "{name}: turbulence percentile");
    }
}
