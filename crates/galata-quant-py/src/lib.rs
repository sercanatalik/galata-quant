//! **galata-quant for Python**: NumPy in, NumPy out.
//!
//! The only crate that knows Python exists. Each function converts at the
//! edge and calls the pure crate; a refusal is raised as
//! `galata_quant.Refused` (a `ValueError`) carrying the crate's reason, which
//! galata-research re-raises as its own `Refused`. polars stays on the Python
//! side: galata-research converts its frames, so this build links no polars
//! and does not follow research's polars version (`add-galata-quant`, D2).

use nalgebra::DMatrix;
use numpy::ndarray::{Array2, Array3};
use numpy::{IntoPyArray, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::create_exception;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use quant::{
    corr as q_corr, ewma as q_ewma, garch as q_garch, har as q_har, joint as q_joint,
    matrix as q_matrix, option as q_option, seasonal as q_seasonal, valuation as q_valuation,
    var as q_var,
};

create_exception!(
    galata_quant,
    Refused,
    PyValueError,
    "A figure the inputs cannot support, with the reason."
);

fn refused(e: quant::Refused) -> PyErr {
    Refused::new_err(e.reason)
}

fn matrix(a: &PyReadonlyArray2<f64>) -> DMatrix<f64> {
    let v = a.as_array();
    DMatrix::from_fn(v.nrows(), v.ncols(), |i, j| v[[i, j]])
}

/// The joint sample of long returns. `missing` marks a null value (a NaN is
/// a value, as in polars). Returns `tickers, ts, close_ts, after_gap, values
/// (rows × instruments), youngest`.
#[pyfunction]
fn joint<'py>(
    py: Python<'py>,
    ticker: Vec<String>,
    ts: PyReadonlyArray1<'py, i64>,
    close_ts: PyReadonlyArray1<'py, i64>,
    value: PyReadonlyArray1<'py, f64>,
    missing: PyReadonlyArray1<'py, bool>,
) -> PyResult<Bound<'py, PyDict>> {
    let (value, missing) = (value.as_array(), missing.as_array());
    if value.len() != missing.len() {
        return Err(Refused::new_err(format!(
            "{} values and {} missing marks",
            value.len(),
            missing.len()
        )));
    }
    let value: Vec<Option<f64>> = value
        .iter()
        .zip(missing.iter())
        .map(|(v, m)| (!m).then_some(*v))
        .collect();
    let ts = ts.as_array().to_vec();
    let close_ts = close_ts.as_array().to_vec();
    let j = q_joint::joint(&ticker, &ts, &close_ts, &value).map_err(refused)?;
    let (rows, width) = (j.rows(), j.width());
    let out = PyDict::new(py);
    out.set_item("tickers", j.tickers)?;
    out.set_item("ts", j.ts.into_pyarray(py))?;
    out.set_item("close_ts", j.close_ts.into_pyarray(py))?;
    out.set_item("after_gap", j.after_gap.into_pyarray(py))?;
    let values = Array2::from_shape_vec((rows, width), j.values)
        .map_err(|e| Refused::new_err(e.to_string()))?;
    out.set_item("values", values.into_pyarray(py))?;
    out.set_item("youngest", j.youngest)?;
    Ok(out)
}

/// What `ewma` returns: the warm-up, Σ and ρ per row.
type EwmaOut<'py> = (
    usize,
    Bound<'py, numpy::PyArray3<f64>>,
    Bound<'py, numpy::PyArray3<f64>>,
);

/// RiskMetrics' EWMA over a joint sample's values (rows × instruments):
/// `(warmup, sigma, rho)`, each of the last two (rows − warmup + 1) × N × N.
#[pyfunction]
#[pyo3(signature = (values, youngest, lam = 0.94, warmup = None))]
fn ewma<'py>(
    py: Python<'py>,
    values: PyReadonlyArray2<'py, f64>,
    youngest: &str,
    lam: f64,
    warmup: Option<usize>,
) -> PyResult<EwmaOut<'py>> {
    let v = values.as_array();
    let (t, n) = (v.nrows(), v.ncols());
    let flat: Vec<f64> = v.iter().copied().collect();
    let (w, sigma) = q_ewma::ewma_path(&flat, t, n, youngest, lam, warmup).map_err(refused)?;
    let k = sigma.len();
    let mut s = Array3::<f64>::zeros((k, n, n));
    let mut r = Array3::<f64>::zeros((k, n, n));
    for (row, m) in sigma.iter().enumerate() {
        let rho = q_ewma::correlation(m);
        for i in 0..n {
            for j in 0..n {
                s[[row, i, j]] = m[(i, j)];
                r[[row, i, j]] = rho[(i, j)];
            }
        }
    }
    Ok((w, s.into_pyarray(py), r.into_pyarray(py)))
}

/// The effective sample of an EWMA at λ over n observations (None: infinitely many).
#[pyfunction]
#[pyo3(signature = (lam, n = None))]
fn ewma_n_eff(lam: f64, n: Option<f64>) -> PyResult<f64> {
    q_ewma::n_eff(lam, n).map_err(refused)
}

/// The default warm-up at λ, ⌈(1 + λ)/(1 − λ)⌉, or `warmup` when given.
#[pyfunction]
#[pyo3(signature = (lam, warmup = None))]
fn ewma_warmup(lam: f64, warmup: Option<usize>) -> PyResult<usize> {
    q_ewma::warmup(lam, warmup).map_err(refused)
}

/// `[(ticker, beta, idiosyncratic_share)]` against the reference.
#[pyfunction]
#[pyo3(signature = (sigma, tickers, reference = "BTC"))]
fn beta(
    sigma: PyReadonlyArray2<'_, f64>,
    tickers: Vec<String>,
    reference: &str,
) -> PyResult<Vec<(String, f64, f64)>> {
    q_matrix::beta(&matrix(&sigma), &tickers, reference).map_err(refused)
}

/// `(covariance_ar, correlation_ar)` over the first `n` eigenvalues.
#[pyfunction]
#[pyo3(signature = (sigma, n = 1))]
fn absorption(sigma: PyReadonlyArray2<'_, f64>, n: usize) -> PyResult<(f64, f64)> {
    q_matrix::absorption(&matrix(&sigma), n).map_err(refused)
}

/// yᵀΣ⁻¹y.
#[pyfunction]
fn mahalanobis(y: PyReadonlyArray1<'_, f64>, sigma: PyReadonlyArray2<'_, f64>) -> PyResult<f64> {
    q_matrix::mahalanobis(&y.as_array().to_vec(), &matrix(&sigma)).map_err(refused)
}

/// A return vector against a Σ: `mahalanobis, chi2_percentile,
/// magnitude_surprise, correlation_surprise` (None under the floor).
#[pyfunction]
fn surprise<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'py, f64>,
    sigma: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let s = q_matrix::surprise(&y.as_array().to_vec(), &matrix(&sigma)).map_err(refused)?;
    let out = PyDict::new(py);
    out.set_item("mahalanobis", s.mahalanobis)?;
    out.set_item("chi2_percentile", s.chi2_percentile)?;
    out.set_item("magnitude_surprise", s.magnitude_surprise)?;
    out.set_item("correlation_surprise", s.correlation_surprise)?;
    Ok(out)
}

/// `(turbulence, percentile)` of a sample's last row (rows × instruments).
#[pyfunction]
fn turbulence(values: PyReadonlyArray2<'_, f64>) -> PyResult<(f64, f64)> {
    let v = values.as_array();
    let flat: Vec<f64> = v.iter().copied().collect();
    q_matrix::turbulence(&flat, v.nrows(), v.ncols()).map_err(refused)
}

/// Parametric VaR, z·√(wᵀΣw), at a confidence (0.99 by default).
#[pyfunction]
#[pyo3(signature = (sigma, w, confidence = 0.99))]
fn parametric_var(sigma: PyReadonlyArray2<'_, f64>, w: Vec<f64>, confidence: f64) -> PyResult<f64> {
    let z = q_var::z(confidence).map_err(refused)?;
    q_var::parametric(&matrix(&sigma), &w, z).map_err(refused)
}

/// `[(marginal, component)]` per exposure, at a confidence (0.99 by default).
#[pyfunction]
#[pyo3(signature = (sigma, w, confidence = 0.99))]
fn component_var(
    sigma: PyReadonlyArray2<'_, f64>,
    w: Vec<f64>,
    confidence: f64,
) -> PyResult<Vec<(f64, f64)>> {
    let z = q_var::z(confidence).map_err(refused)?;
    Ok(q_var::components(&matrix(&sigma), &w, z)
        .map_err(refused)?
        .into_iter()
        .map(|c| (c.marginal, c.component))
        .collect())
}

/// `[(alone, share)]` per group of exposures (a strategy's, say): its VaR
/// alone and its share of the book's, at a confidence (0.99 by default).
#[pyfunction]
#[pyo3(signature = (sigma, total, groups, confidence = 0.99))]
fn grouped_var(
    sigma: PyReadonlyArray2<'_, f64>,
    total: Vec<f64>,
    groups: Vec<Vec<f64>>,
    confidence: f64,
) -> PyResult<Vec<(f64, f64)>> {
    let z = q_var::z(confidence).map_err(refused)?;
    Ok(q_var::grouped(&matrix(&sigma), &total, &groups, z)
        .map_err(refused)?
        .into_iter()
        .map(|g| (g.alone, g.share))
        .collect())
}

fn right_of(right: &str) -> PyResult<q_option::Right> {
    match right {
        "call" | "C" => Ok(q_option::Right::Call),
        "put" | "P" => Ok(q_option::Right::Put),
        other => Err(Refused::new_err(format!(
            "right={other:?} must be \"call\" or \"put\" (or \"C\", \"P\")"
        ))),
    }
}

/// Black-76 on a forward: `{value, delta, gamma, vega, theta}` per unit, the
/// value discounted by `discount` and the greeks those of the undiscounted
/// price, in Derive's units (vega per volatility point, theta per day).
#[pyfunction]
#[pyo3(name = "black76", signature = (right, forward, strike, expiry, vol, discount = 1.0))]
fn option_black76<'py>(
    py: Python<'py>,
    right: &str,
    forward: f64,
    strike: f64,
    expiry: f64,
    vol: f64,
    discount: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let p = q_option::black76(right_of(right)?, forward, strike, expiry, vol, discount)
        .map_err(refused)?;
    let out = PyDict::new(py);
    out.set_item("value", p.value)?;
    out.set_item("delta", p.delta)?;
    out.set_item("gamma", p.gamma)?;
    out.set_item("vega", p.vega)?;
    out.set_item("theta", p.theta)?;
    Ok(out)
}

/// Option legs revalued at each relative spot shock (forward × (1 + shock);
/// volatility, expiry and discount held). One array per leg field, one entry
/// per leg. Returns `{shock, value, delta, gamma}` summed per shock, and
/// `legs: {value, delta, gamma}` as shocks × legs, each amount-weighted.
#[pyfunction]
#[pyo3(name = "revalue", signature = (amount, right, strike, expiry, vol, forward, discount, shocks))]
#[allow(clippy::too_many_arguments)]
fn option_revalue<'py>(
    py: Python<'py>,
    amount: Vec<f64>,
    right: Vec<String>,
    strike: Vec<f64>,
    expiry: Vec<f64>,
    vol: Vec<f64>,
    forward: Vec<f64>,
    discount: Vec<f64>,
    shocks: Vec<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let n = amount.len();
    for (name, len) in [
        ("right", right.len()),
        ("strike", strike.len()),
        ("expiry", expiry.len()),
        ("vol", vol.len()),
        ("forward", forward.len()),
        ("discount", discount.len()),
    ] {
        if len != n {
            return Err(Refused::new_err(format!(
                "{name} has {len} legs and amount {n}"
            )));
        }
    }
    let legs = (0..n)
        .map(|i| {
            Ok(q_option::Leg {
                amount: amount[i],
                right: right_of(&right[i])?,
                strike: strike[i],
                expiry: expiry[i],
                vol: vol[i],
                forward: forward[i],
                discount: discount[i],
            })
        })
        .collect::<PyResult<Vec<_>>>()?;
    let grid = q_option::revalue(&legs, &shocks).map_err(refused)?;
    let column =
        |f: fn(&q_option::Held) -> f64| grid.iter().map(|s| f(&s.total)).collect::<Vec<_>>();
    let per_leg = |f: fn(&q_option::Held) -> f64| {
        grid.iter()
            .map(|s| s.legs.iter().map(f).collect::<Vec<_>>())
            .collect::<Vec<_>>()
    };
    let out = PyDict::new(py);
    out.set_item("shock", grid.iter().map(|s| s.shock).collect::<Vec<_>>())?;
    out.set_item("value", column(|h| h.value))?;
    out.set_item("delta", column(|h| h.delta))?;
    out.set_item("gamma", column(|h| h.gamma))?;
    let by_leg = PyDict::new(py);
    by_leg.set_item("value", per_leg(|h| h.value))?;
    by_leg.set_item("delta", per_leg(|h| h.delta))?;
    by_leg.set_item("gamma", per_leg(|h| h.gamma))?;
    out.set_item("legs", by_leg)?;
    Ok(out)
}

// ---- galata_quant.valuation (0.4.0, `consolidate-valuation`) ----------------

/// A non-finite input is refused, naming it: the crate's figures assume
/// finite numbers.
fn finite(name: &str, values: &[f64]) -> PyResult<()> {
    match values.iter().position(|v| !v.is_finite()) {
        Some(i) => Err(Refused::new_err(format!("{name}[{i}] is not finite"))),
        None => Ok(()),
    }
}

fn same_length(n: usize, columns: &[(&str, usize)]) -> PyResult<()> {
    for (name, len) in columns {
        if *len != n {
            return Err(Refused::new_err(format!(
                "{name} has {len} rows and units {n}"
            )));
        }
    }
    Ok(())
}

/// A book's exposure: each holding's `what`, `factor`, `leg` (`spot`,
/// `perp`, `option`) and signed `units` of its factor, and each factor's
/// price. Returns `by_factor: {factor: {spot, perp, options, net}}`,
/// `gross` (None while a holding is unvalued) and `unvalued: [{what, why}]`.
#[pyfunction]
#[pyo3(name = "exposure", signature = (what, factor, leg, units, prices))]
fn valuation_exposure<'py>(
    py: Python<'py>,
    what: Vec<String>,
    factor: Vec<String>,
    leg: Vec<String>,
    units: Vec<f64>,
    prices: std::collections::BTreeMap<String, f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let n = units.len();
    same_length(
        n,
        &[
            ("what", what.len()),
            ("factor", factor.len()),
            ("leg", leg.len()),
        ],
    )?;
    finite("units", &units)?;
    let priced: Vec<f64> = prices.values().copied().collect();
    finite("prices", &priced)?;
    let held = (0..n)
        .map(|i| {
            Ok(q_valuation::Held {
                what: what[i].clone(),
                factor: factor[i].clone(),
                leg: match leg[i].as_str() {
                    "spot" => q_valuation::Leg::Spot,
                    "perp" => q_valuation::Leg::Perp,
                    "option" => q_valuation::Leg::Option,
                    other => {
                        return Err(Refused::new_err(format!(
                            "leg[{i}] is {other:?}: spot, perp or option"
                        )));
                    }
                },
                units: units[i],
            })
        })
        .collect::<PyResult<Vec<_>>>()?;
    let e = q_valuation::exposure(&held, &prices);
    let by_factor = PyDict::new(py);
    for (f, legs) in &e.by_factor {
        let d = PyDict::new(py);
        d.set_item("spot", legs.spot)?;
        d.set_item("perp", legs.perp)?;
        d.set_item("options", legs.options)?;
        d.set_item("net", legs.net)?;
        by_factor.set_item(f, d)?;
    }
    let unvalued = e
        .unvalued
        .iter()
        .map(|u| {
            let d = PyDict::new(py);
            d.set_item("what", &u.what)?;
            d.set_item("why", &u.why)?;
            Ok(d)
        })
        .collect::<PyResult<Vec<_>>>()?;
    let out = PyDict::new(py);
    out.set_item("by_factor", by_factor)?;
    out.set_item("gross", e.gross)?;
    out.set_item("unvalued", unvalued)?;
    Ok(out)
}

/// A holding's greeks in USD at the mark, from its amount and the venue's
/// greeks per contract; a greek not given is None.
#[pyfunction]
#[pyo3(name = "usd_greeks", signature = (amount, mark, delta=None, gamma=None, vega=None, theta=None))]
fn valuation_usd_greeks<'py>(
    py: Python<'py>,
    amount: f64,
    mark: f64,
    delta: Option<f64>,
    gamma: Option<f64>,
    vega: Option<f64>,
    theta: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let given: Vec<f64> = [Some(amount), Some(mark), delta, gamma, vega, theta]
        .into_iter()
        .flatten()
        .collect();
    finite("the greeks' inputs", &given)?;
    let g = q_valuation::usd_greeks(
        amount,
        q_valuation::Greeks {
            delta,
            gamma,
            vega,
            theta,
        },
        mark,
    );
    let out = PyDict::new(py);
    out.set_item("delta", g.delta)?;
    out.set_item("gamma_1pct", g.gamma_1pct)?;
    out.set_item("vega_point", g.vega_point)?;
    out.set_item("theta_day", g.theta_day)?;
    Ok(out)
}

/// The 1-day gamma loss at 99% of an underlying's summed gamma.
#[pyfunction]
#[pyo3(name = "gamma_loss_99")]
fn valuation_gamma_loss_99(gamma: f64, sigma: f64, price: f64) -> PyResult<f64> {
    finite("gamma, sigma and price", &[gamma, sigma, price])?;
    Ok(q_valuation::gamma_loss_99(gamma, sigma, price))
}

/// The vega loss of an underlying's summed vega at a shock in points.
#[pyfunction]
#[pyo3(name = "vega_loss")]
fn valuation_vega_loss(vega: f64, shock_points: f64) -> PyResult<f64> {
    finite("vega and shock_points", &[vega, shock_points])?;
    Ok(q_valuation::vega_loss(vega, shock_points))
}

/// An expiry's discount factor implied by its options' marks.
#[pyfunction]
#[pyo3(name = "implied_discount", signature = (mark, value, forward, floor))]
fn valuation_implied_discount(
    mark: Vec<f64>,
    value: Vec<f64>,
    forward: Vec<f64>,
    floor: f64,
) -> PyResult<f64> {
    let n = mark.len();
    for (name, len) in [("value", value.len()), ("forward", forward.len())] {
        if len != n {
            return Err(Refused::new_err(format!(
                "{name} has {len} options and mark {n}"
            )));
        }
    }
    for (name, col) in [("mark", &mark), ("value", &value), ("forward", &forward)] {
        finite(name, col)?;
    }
    finite("floor", &[floor])?;
    let options: Vec<q_valuation::Marked> = (0..n)
        .map(|i| q_valuation::Marked {
            mark: mark[i],
            value: value[i],
            forward: forward[i],
        })
        .collect();
    Ok(q_valuation::implied_discount(&options, floor))
}

/// HAR or HARQ forecasts of realized variance from every origin `first ..`
/// of `rv`, at each of `horizons`: galata-research's `gr.models.vol.har` on
/// an expanding window refitted at every origin, with its arguments' names.
/// `rv` and `rq` are one ticker's whole buckets in order (`rq` is read by
/// `harq` alone); `first` is the row of the first origin, where research
/// passes a `split` instant. Returns `origin, h, variance, cum_variance,
/// filtered`, one entry per origin and horizon.
#[pyfunction]
#[pyo3(signature = (rv, rq = None, *, model = "har", first, horizons = vec![1], lags = (1, 7, 30), min_obs = 250))]
#[allow(clippy::too_many_arguments)]
fn har<'py>(
    py: Python<'py>,
    rv: PyReadonlyArray1<'py, f64>,
    rq: Option<PyReadonlyArray1<'py, f64>>,
    model: &str,
    first: usize,
    horizons: Vec<usize>,
    lags: (usize, usize, usize),
    min_obs: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let model = q_har::Model::named(model).map_err(refused)?;
    let rv = rv.as_array().to_vec();
    let rq = rq.map(|q| q.as_array().to_vec()).unwrap_or_default();
    let rows = q_har::walk(
        model,
        &rv,
        &rq,
        first,
        &horizons,
        [lags.0, lags.1, lags.2],
        min_obs,
    )
    .map_err(refused)?;
    let out = PyDict::new(py);
    let column = |f: fn(&q_har::Forecast) -> f64| -> Vec<f64> { rows.iter().map(f).collect() };
    out.set_item(
        "origin",
        rows.iter()
            .map(|r| r.origin as i64)
            .collect::<Vec<_>>()
            .into_pyarray(py),
    )?;
    out.set_item(
        "h",
        rows.iter()
            .map(|r| r.h as i64)
            .collect::<Vec<_>>()
            .into_pyarray(py),
    )?;
    out.set_item("variance", column(|r| r.variance).into_pyarray(py))?;
    out.set_item("cum_variance", column(|r| r.cum_variance).into_pyarray(py))?;
    out.set_item(
        "filtered",
        rows.iter()
            .map(|r| r.filtered)
            .collect::<Vec<_>>()
            .into_pyarray(py),
    )?;
    Ok(out)
}

fn garch_spec(model: &str, dist: &str) -> PyResult<q_garch::Spec> {
    let model = match model {
        "garch" => q_garch::Model::Garch,
        "gjr" => q_garch::Model::Gjr,
        other => {
            return Err(Refused::new_err(format!(
                "model={other:?} is not one galata-quant fits: garch, gjr"
            )));
        }
    };
    let dist = match dist {
        "normal" => q_garch::Dist::Normal,
        "t" => q_garch::Dist::StudentsT,
        other => {
            return Err(Refused::new_err(format!(
                "dist={other:?} is not one galata-quant fits: normal, t"
            )));
        }
    };
    Ok(q_garch::Spec { model, dist })
}

fn filtered<'py>(
    py: Python<'py>,
    out: &Bound<'py, PyDict>,
    at: &q_garch::Filtered,
) -> PyResult<()> {
    out.set_item("loglik", at.loglik)?;
    out.set_item("sigma", at.sigma.clone().into_pyarray(py))?;
    out.set_item("z", at.z.clone().into_pyarray(py))?;
    out.set_item("terms", at.terms.clone().into_pyarray(py))?;
    out.set_item("forecast", at.forecast)?;
    Ok(())
}

/// A constant mean and a (1,1) GARCH or GJR with normal or Student-t errors,
/// fitted to `y` (returns as arch is given them: research passes returns ×
/// 100). Returns `names, params, std_err, loglik, sigma, z, terms,
/// forecast, converged, nobs, start`, in arch's parameter order.
#[pyfunction]
#[pyo3(signature = (y, *, model = "garch", dist = "t", min_obs = 500))]
fn garch_fit<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'py, f64>,
    model: &str,
    dist: &str,
    min_obs: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let spec = garch_spec(model, dist)?;
    let y = y.as_array().to_vec();
    let fit = q_garch::fit(spec, &y, min_obs).map_err(refused)?;
    let out = PyDict::new(py);
    out.set_item("names", spec.names())?;
    out.set_item("params", fit.params.clone())?;
    out.set_item("std_err", fit.std_err.clone())?;
    out.set_item("converged", fit.converged)?;
    out.set_item("nobs", fit.nobs)?;
    out.set_item("start", fit.start.clone())?;
    filtered(py, &out, &fit.at)?;
    Ok(out)
}

/// `y` filtered at given `params` (arch's order): what arch's `fix` gives.
/// Returns `loglik, sigma, z, terms, forecast`.
#[pyfunction]
#[pyo3(signature = (y, params, *, model = "garch", dist = "t"))]
fn garch_filter<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'py, f64>,
    params: Vec<f64>,
    model: &str,
    dist: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let spec = garch_spec(model, dist)?;
    if params.len() != spec.names().len() {
        return Err(Refused::new_err(format!(
            "{} parameters given, {} expected: {}",
            params.len(),
            spec.names().len(),
            spec.names().join(", ")
        )));
    }
    let y = y.as_array().to_vec();
    let out = PyDict::new(py);
    filtered(py, &out, &q_garch::filter(spec, &params, &y))?;
    Ok(out)
}

/// One-step variance forecasts from every origin `fit_len - 1 ..` of `y`,
/// at `params` fitted on `y[:fit_len]`: arch's `forecast(start=fit_len - 1)`.
#[pyfunction]
#[pyo3(signature = (y, params, fit_len, *, model = "garch", dist = "t"))]
fn garch_forecasts<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'py, f64>,
    params: Vec<f64>,
    fit_len: usize,
    model: &str,
    dist: &str,
) -> PyResult<Bound<'py, numpy::PyArray1<f64>>> {
    let spec = garch_spec(model, dist)?;
    let y = y.as_array().to_vec();
    if fit_len == 0 || fit_len > y.len() || params.len() != spec.names().len() {
        return Err(Refused::new_err(format!(
            "fit_len={fit_len} of {} returns, {} parameters: not a fit of this series",
            y.len(),
            params.len()
        )));
    }
    Ok(q_garch::forecasts(spec, &params, fit_len, &y).into_pyarray(py))
}

/// The correlation step on standardised returns `z` (T × N): `corr="ccc"`
/// (R̄ = Q̄ normalised, a = b = 0) or `"dcc"` (a, b by Gaussian QML).
/// Returns `a, b, qbar, loglik, converged`, as research's `estimate`.
#[pyfunction]
#[pyo3(signature = (z, *, corr = "dcc"))]
fn corr_estimate<'py>(
    py: Python<'py>,
    z: PyReadonlyArray2<'py, f64>,
    corr: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let z = matrix(&z);
    let out = PyDict::new(py);
    let to_array =
        |m: &DMatrix<f64>| Array2::from_shape_fn((m.nrows(), m.ncols()), |(i, j)| m[(i, j)]);
    match corr {
        "ccc" => {
            let c = q_corr::ccc(&z).map_err(refused)?;
            out.set_item("a", 0.0)?;
            out.set_item("b", 0.0)?;
            out.set_item("loglik", q_corr::dcc_loglik(&z, 0.0, 0.0, &c.qbar))?;
            out.set_item("converged", true)?;
            out.set_item("qbar", to_array(&c.qbar).into_pyarray(py))?;
        }
        "dcc" => {
            let d = q_corr::dcc(&z).map_err(refused)?;
            out.set_item("a", d.a)?;
            out.set_item("b", d.b)?;
            out.set_item("loglik", d.loglik)?;
            out.set_item("converged", d.converged)?;
            out.set_item("qbar", to_array(&d.qbar).into_pyarray(py))?;
        }
        other => {
            return Err(Refused::new_err(format!(
                "corr={other:?} is not one galata-quant estimates: ccc, dcc"
            )));
        }
    }
    Ok(out)
}

/// Hour-of-day seasonal factors from long returns, fitted over
/// `[fit_start, fit_end]` (µs). Returns `ticker, weekday, hour, n, factor`,
/// one entry per occupied cell, sorted.
#[pyfunction]
fn seasonal_hour_of_day<'py>(
    py: Python<'py>,
    tickers: Vec<String>,
    ts: PyReadonlyArray1<'py, i64>,
    close_ts: PyReadonlyArray1<'py, i64>,
    values: PyReadonlyArray1<'py, f64>,
    fit_start: i64,
    fit_end: i64,
) -> PyResult<Bound<'py, PyDict>> {
    let (ts, close_ts, values) = (ts.as_array(), close_ts.as_array(), values.as_array());
    let mut names: Vec<String> = tickers.clone();
    names.sort();
    names.dedup();
    let obs: Vec<q_seasonal::Obs> = (0..tickers.len())
        .map(|k| q_seasonal::Obs {
            ticker: names.binary_search(&tickers[k]).expect("named"),
            ts: ts[k],
            close_ts: close_ts[k],
            value: values[k],
        })
        .collect();
    let f = q_seasonal::hour_of_day(&obs, &names, fit_start, fit_end).map_err(refused)?;
    let out = PyDict::new(py);
    out.set_item(
        "ticker",
        f.cells
            .keys()
            .map(|k| names[k.0].clone())
            .collect::<Vec<_>>(),
    )?;
    out.set_item(
        "weekday",
        f.cells.keys().map(|k| k.1 as i64).collect::<Vec<_>>(),
    )?;
    out.set_item(
        "hour",
        f.cells.keys().map(|k| k.2 as i64).collect::<Vec<_>>(),
    )?;
    out.set_item(
        "n",
        f.cells.values().map(|v| v.n as i64).collect::<Vec<_>>(),
    )?;
    out.set_item(
        "factor",
        f.cells
            .values()
            .map(|v| v.factor)
            .collect::<Vec<_>>()
            .into_pyarray(py),
    )?;
    Ok(out)
}

/// Galata's proven calculations, computed in Rust (`galata-quant`).
#[pymodule]
fn galata_quant(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // `galata_quant.option`, importable as a module of its own.
    let option = PyModule::new(m.py(), "option")?;
    option.add_function(wrap_pyfunction!(option_black76, &option)?)?;
    option.add_function(wrap_pyfunction!(option_revalue, &option)?)?;
    m.add_submodule(&option)?;
    m.py()
        .import("sys")?
        .getattr("modules")?
        .set_item("galata_quant.option", &option)?;

    // `galata_quant.valuation`.
    let valuation = PyModule::new(m.py(), "valuation")?;
    valuation.add_function(wrap_pyfunction!(valuation_exposure, &valuation)?)?;
    valuation.add_function(wrap_pyfunction!(valuation_usd_greeks, &valuation)?)?;
    valuation.add_function(wrap_pyfunction!(valuation_gamma_loss_99, &valuation)?)?;
    valuation.add_function(wrap_pyfunction!(valuation_vega_loss, &valuation)?)?;
    valuation.add_function(wrap_pyfunction!(valuation_implied_discount, &valuation)?)?;
    m.add_submodule(&valuation)?;
    m.py()
        .import("sys")?
        .getattr("modules")?
        .set_item("galata_quant.valuation", &valuation)?;

    m.add("Refused", m.py().get_type::<Refused>())?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    for f in [
        wrap_pyfunction!(joint, m)?,
        wrap_pyfunction!(ewma, m)?,
        wrap_pyfunction!(ewma_n_eff, m)?,
        wrap_pyfunction!(ewma_warmup, m)?,
        wrap_pyfunction!(beta, m)?,
        wrap_pyfunction!(absorption, m)?,
        wrap_pyfunction!(mahalanobis, m)?,
        wrap_pyfunction!(surprise, m)?,
        wrap_pyfunction!(turbulence, m)?,
        wrap_pyfunction!(parametric_var, m)?,
        wrap_pyfunction!(component_var, m)?,
        wrap_pyfunction!(grouped_var, m)?,
        wrap_pyfunction!(har, m)?,
        wrap_pyfunction!(garch_fit, m)?,
        wrap_pyfunction!(garch_filter, m)?,
        wrap_pyfunction!(garch_forecasts, m)?,
        wrap_pyfunction!(corr_estimate, m)?,
        wrap_pyfunction!(seasonal_hour_of_day, m)?,
    ] {
        m.add_function(f)?;
    }
    Ok(())
}
