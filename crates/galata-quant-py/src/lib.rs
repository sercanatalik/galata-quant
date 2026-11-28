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
use quant::{ewma as q_ewma, joint as q_joint, matrix as q_matrix, var as q_var};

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

/// Galata's proven calculations, computed in Rust (`galata-quant`).
#[pymodule]
fn galata_quant(m: &Bound<'_, PyModule>) -> PyResult<()> {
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
    ] {
        m.add_function(f)?;
    }
    Ok(())
}
