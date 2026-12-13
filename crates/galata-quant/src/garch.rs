//! **The univariate GARCH family**: a constant mean and a (1,1) variance,
//! GARCH or GJR, with normal or standardised Student-t errors, fitted by
//! maximum likelihood (`port-fitted-covariance-to-rust`, design D1).
//!
//! At given parameters this is arch 8.0's `ConstantMean(GARCH(p=1, o, q=1))`
//! term for term, and is held to it at 1e-12 (design D2):
//!
//! - the backcast: the first 75 squared residuals weighted by 0.94ᵏ;
//! - the variance bounds arch clips σ²ₜ to, from an EWMA of the residuals;
//! - σ²ₜ = ω + α e²ₜ₋₁ + γ e²ₜ₋₁ 1(eₜ₋₁ < 0) + β σ²ₜ₋₁, with the backcast
//!   for the term before the first (γ takes half of it);
//! - the log-likelihood per observation and in total, numpy's sum;
//! - the starting grid arch searches, and the Student-t's start from the
//!   kurtosis;
//! - the one-step forecast after the last return, and σ and z in sample;
//! - standard errors: arch's sandwich from statsmodels' finite differences.
//!
//! The fit is this crate's own (`optimise`): from arch's start, over
//! (μ, ω, s, u…, ν), where s is the persistence α + γ/2 + β and the u's
//! share it out, so persistence below one is a bound like the others. Its
//! answer is checked against arch's, not held to it: its log-likelihood must
//! be no lower than arch's less 1e-6 × n. The box it searches contains
//! arch's feasible set (for GJR, α may reach 2 and γ −2 where arch stops at
//! 1 and −1; those corners have β near zero and are not where a fit lands).
//!
//! Inputs are returns as arch is given them: the caller scales (galata's
//! calculators and galata-research fit returns × 100).

use crate::Refused;
use crate::optimise::{self, Options};
use crate::sum;

/// The variance process.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Model {
    /// GARCH(1,1).
    Garch,
    /// GJR(1,1): a negative return's square adds γ more.
    Gjr,
}

/// The standardised errors' distribution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dist {
    /// Normal.
    Normal,
    /// Student-t with unit variance, ν > 2.
    StudentsT,
}

/// A model and a distribution: what is fitted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Spec {
    /// The variance process.
    pub model: Model,
    /// The errors' distribution.
    pub dist: Dist,
}

impl Spec {
    /// Parameters in arch's order: μ, ω, α, (γ), β, (ν).
    pub fn names(&self) -> Vec<&'static str> {
        let mut names = vec!["mu", "omega", "alpha[1]"];
        if self.model == Model::Gjr {
            names.push("gamma[1]");
        }
        names.push("beta[1]");
        if self.dist == Dist::StudentsT {
            names.push("nu");
        }
        names
    }

    fn vol_len(&self) -> usize {
        if self.model == Model::Gjr { 4 } else { 3 }
    }

    /// The persistence of the variance: α + β, or for GJR α + γκ + β with
    /// κ = E[z² 1(z < 0)] = ½ for a symmetric z.
    pub fn persistence(&self, params: &[f64]) -> f64 {
        match self.model {
            Model::Garch => params[2] + params[3],
            Model::Gjr => params[2] + params[3] * 0.5 + params[4],
        }
    }
}

/// arch's backcast: Σ wₖ e²ₖ over the first min(75, n), wₖ ∝ 0.94ᵏ.
pub fn backcast(resids: &[f64]) -> f64 {
    let tau = resids.len().min(75);
    let raw: Vec<f64> = (0..tau).map(|k| 0.94f64.powf(k as f64)).collect();
    // `w / sum(w)` with Python's own sum: in order, from zero.
    let mut total = 0.0;
    for w in &raw {
        total += w;
    }
    let terms: Vec<f64> = (0..tau)
        .map(|k| resids[k].abs().powi(2) * (raw[k] / total))
        .collect();
    sum::pairwise(&terms)
}

/// arch's loose bounds on each σ²ₜ: an EWMA of the residuals over 1e6 and
/// times 1e6, floored at var/1e8 and capped at 1e7 (1 + max e²).
pub fn variance_bounds(resids: &[f64]) -> Vec<[f64; 2]> {
    let n = resids.len();
    let tau = n.min(75);
    let raw: Vec<f64> = (0..tau).map(|k| 0.94f64.powf(k as f64)).collect();
    let mut total = 0.0;
    for w in &raw {
        total += w;
    }
    let mut initial = 0.0;
    for k in 0..tau {
        initial += (raw[k] / total) * (resids[k] * resids[k]);
    }
    // ewma_recursion: GARCH(1,1) with ω = 0, α = 1 − λ, β = λ, the backcast
    // the initial value, unbounded.
    let lam = 0.94;
    let mut ewma = vec![0.0; n];
    for t in 0..n {
        let mut s = 0.0;
        s += if t == 0 {
            (1.0 - lam) * initial
        } else {
            (1.0 - lam) * (resids[t - 1] * resids[t - 1])
        };
        s += if t == 0 {
            lam * initial
        } else {
            lam * ewma[t - 1]
        };
        ewma[t] = s;
    }
    let mean = sum::mean(resids);
    let centred: Vec<f64> = resids.iter().map(|r| (r - mean).abs().powi(2)).collect();
    let var = sum::mean(&centred);
    let max_sq = resids
        .iter()
        .map(|r| r.powi(2))
        .fold(f64::NEG_INFINITY, f64::max);
    let min_upper = 1.0 + max_sq;
    let (lower, upper) = (var / 1e8, 1e7 * (1.0 + max_sq));
    ewma.iter()
        .map(|v| {
            let mut b = [v / 1e6, v * 1e6];
            if b[0] < lower {
                b[0] = lower;
            }
            if b[1] < min_upper {
                b[1] = min_upper;
            }
            if b[1] > upper {
                b[1] = upper;
            }
            b
        })
        .collect()
}

fn bounds_check(s: f64, b: [f64; 2]) -> f64 {
    if s < b[0] {
        b[0]
    } else if s > b[1] {
        if s > f64::MAX {
            b[1] + 1000.0
        } else {
            b[1] + (s / b[1]).ln()
        }
    } else {
        s
    }
}

/// σ²ₜ by arch's recursion, at the variance parameters (ω, α, (γ), β).
pub fn variance(
    model: Model,
    vol: &[f64],
    resids: &[f64],
    backcast: f64,
    bounds: &[[f64; 2]],
) -> Vec<f64> {
    let n = resids.len();
    let mut s2 = vec![0.0; n];
    for t in 0..n {
        let mut s = vol[0];
        let mut loc = 1;
        s += if t == 0 {
            vol[loc] * backcast
        } else {
            vol[loc] * (resids[t - 1] * resids[t - 1])
        };
        loc += 1;
        if model == Model::Gjr {
            s += if t == 0 {
                vol[loc] * 0.5 * backcast
            } else {
                let neg = if resids[t - 1] < 0.0 { 1.0 } else { 0.0 };
                vol[loc] * (resids[t - 1] * resids[t - 1]) * neg
            };
            loc += 1;
        }
        s += if t == 0 {
            vol[loc] * backcast
        } else {
            vol[loc] * s2[t - 1]
        };
        s2[t] = bounds_check(s, bounds[t]);
    }
    s2
}

fn ln_gamma(x: f64) -> f64 {
    libm::lgamma(x)
}

/// Each observation's log-likelihood at `params` (arch's order).
pub fn terms(
    spec: Spec,
    params: &[f64],
    y: &[f64],
    backcast: f64,
    bounds: &[[f64; 2]],
) -> Vec<f64> {
    let mu = params[0];
    let resids: Vec<f64> = y.iter().map(|v| v - mu).collect();
    let vol = &params[1..1 + spec.vol_len()];
    let s2 = variance(spec.model, vol, &resids, backcast, bounds);
    match spec.dist {
        Dist::Normal => resids
            .iter()
            .zip(&s2)
            .map(|(e, s)| -0.5 * ((2.0 * std::f64::consts::PI).ln() + s.ln() + (e * e) / s))
            .collect(),
        Dist::StudentsT => {
            let nu = params[params.len() - 1];
            let c = ln_gamma((nu + 1.0) / 2.0)
                - ln_gamma(nu / 2.0)
                - (std::f64::consts::PI * (nu - 2.0)).ln() / 2.0;
            resids
                .iter()
                .zip(&s2)
                .map(|(e, s)| {
                    let mut l = c;
                    l -= 0.5 * s.ln();
                    l -= ((nu + 1.0) / 2.0) * (1.0 + (e * e) / (s * (nu - 2.0))).ln();
                    l
                })
                .collect()
        }
    }
}

/// arch's grid of starts for the variance: (α, γ, persistence) over
/// {0.01, 0.05, 0.1, 0.2}² × {0.5, 0.7, 0.9, 0.98}, each with its normal
/// log-likelihood, in arch's order. A GARCH ignores γ, so its 64 points are
/// 16 distinct ones, each four times.
fn grid(spec: Spec, resids: &[f64], bc: f64, bounds: &[[f64; 2]]) -> Vec<(f64, Vec<f64>)> {
    let squares: Vec<f64> = resids.iter().map(|r| r.abs().powi(2)).collect();
    let target = sum::mean(&squares);
    let squares2: Vec<f64> = resids.iter().map(|r| r * r).collect();
    let scale = sum::mean(&squares2) / target.powf(1.0);
    let target = target * scale.powf(1.0);
    let alphas = [0.01, 0.05, 0.1, 0.2];
    let abg = [0.5, 0.7, 0.9, 0.98];
    let mut out = Vec::with_capacity(64);
    for &alpha in &alphas {
        for &gamma in &alphas {
            for &persistence in &abg {
                let mut agb = persistence;
                let mut sv = vec![(1.0 - agb) * target; spec.vol_len()];
                sv[1] = alpha;
                agb -= alpha;
                if spec.model == Model::Gjr {
                    sv[2] = gamma;
                    agb -= gamma / 2.0;
                }
                let last = sv.len() - 1;
                sv[last] = agb;
                let s2 = variance(spec.model, &sv, resids, bc, bounds);
                let lls: Vec<f64> = resids
                    .iter()
                    .zip(&s2)
                    .map(|(e, s)| {
                        -0.5 * ((2.0 * std::f64::consts::PI).ln() + s.ln() + e.powi(2) / s)
                    })
                    .collect();
                out.push((sum::pairwise(&lls), sv));
            }
        }
    }
    out
}

/// A full start from a grid point: μ, the point, and for t, ν from the
/// kurtosis of the residuals that point standardises.
fn start_at(
    spec: Spec,
    mean: f64,
    sv: &[f64],
    resids: &[f64],
    bc: f64,
    bounds: &[[f64; 2]],
) -> Vec<f64> {
    let mut start = vec![mean];
    start.extend_from_slice(sv);
    if spec.dist == Dist::StudentsT {
        let s2 = variance(spec.model, sv, resids, bc, bounds);
        let std: Vec<f64> = resids.iter().zip(&s2).map(|(e, s)| e / s.sqrt()).collect();
        let k = kurtosis(&std);
        let nu = if k > 3.75 {
            (4.0 * k - 6.0) / (k - 3.0)
        } else {
            12.0
        };
        start.push(nu.max(4.0));
    }
    start
}

/// What arch starts its search from: the mean of y, the best of its grid of
/// (α, γ, persistence) by a normal likelihood, and for t, ν from the
/// kurtosis of the residuals that grid point standardises.
pub fn starting_values(spec: Spec, y: &[f64]) -> Vec<f64> {
    starts(spec, y, 1).remove(0)
}

/// The `k` best distinct starts of arch's grid by its normal likelihood,
/// best first; the first is arch's own start (np.argmax: the first of equal
/// values).
pub fn starts(spec: Spec, y: &[f64], k: usize) -> Vec<Vec<f64>> {
    let mean = sum::mean(y);
    let resids: Vec<f64> = y.iter().map(|v| v - mean).collect();
    let bc = backcast(&resids);
    let bounds = variance_bounds(&resids);
    let mut points = grid(spec, &resids, bc, &bounds);
    // Stable: equal likelihoods keep arch's order.
    points.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut chosen: Vec<Vec<f64>> = Vec::new();
    for (_, sv) in points {
        if chosen.len() == k {
            break;
        }
        if !chosen.contains(&sv) {
            chosen.push(sv);
        }
    }
    chosen
        .iter()
        .map(|sv| start_at(spec, mean, sv, &resids, bc, &bounds))
        .collect()
}

/// scipy's `stats.kurtosis(fisher=False)`: m4 / m2², moments about the mean.
fn kurtosis(a: &[f64]) -> f64 {
    let mean = sum::mean(a);
    let d: Vec<f64> = a.iter().map(|v| v - mean).collect();
    let m2 = sum::mean(&d.iter().map(|v| v * v).collect::<Vec<_>>());
    let m4 = sum::mean(&d.iter().map(|v| (v * v) * (v * v)).collect::<Vec<_>>());
    m4 / (m2 * m2)
}

/// One series at given parameters: what arch reports of a fit, or of a
/// model fixed at those parameters.
#[derive(Debug, Clone)]
pub struct Filtered {
    /// The log-likelihood, numpy's sum of the terms.
    pub loglik: f64,
    /// Each observation's log-likelihood.
    pub terms: Vec<f64>,
    /// σₜ in sample.
    pub sigma: Vec<f64>,
    /// zₜ = (yₜ − μ) / σₜ.
    pub z: Vec<f64>,
    /// σ² of the observation after the last.
    pub forecast: f64,
}

/// The series' backcast and bounds, from its residuals about its own mean, as
/// arch fixes them before its search.
pub fn presample(y: &[f64]) -> (f64, Vec<[f64; 2]>) {
    let mean = sum::mean(y);
    let resids: Vec<f64> = y.iter().map(|v| v - mean).collect();
    (backcast(&resids), variance_bounds(&resids))
}

/// σ, z, the likelihood and the one-step forecast at `params`.
pub fn filter(spec: Spec, params: &[f64], y: &[f64]) -> Filtered {
    let (bc, bounds) = presample(y);
    let terms = terms(spec, params, y, bc, &bounds);
    let mu = params[0];
    let resids: Vec<f64> = y.iter().map(|v| v - mu).collect();
    let vol = &params[1..1 + spec.vol_len()];
    let s2 = variance(spec.model, vol, &resids, bc, &bounds);
    let sigma: Vec<f64> = s2.iter().map(|s| s.sqrt()).collect();
    let z = resids.iter().zip(&sigma).map(|(e, s)| e / s).collect();
    let n = y.len();
    let forecast = forecasts(spec, params, n, y)[0];
    Filtered {
        loglik: sum::pairwise(&terms),
        terms,
        sigma,
        z,
        forecast,
    }
}

/// One-step variance forecasts from every origin `fit_len − 1 … n − 1` of
/// `y`, at `params` fitted on `y[..fit_len]`: arch's `forecast(start=…)`.
///
/// As arch forecasts, not as it fits: the backcast is taken from the fitted
/// sample's residuals about the *fitted* μ, and the bounds from all of `y`'s;
/// the recursion runs through `y` with the parameters fixed, so an origin
/// after the fit sees the returns up to it. The forecast from origin t is
/// σ²ₜ₊₁, clipped to the next return's bounds; the last is not clipped.
pub fn forecasts(spec: Spec, params: &[f64], fit_len: usize, y: &[f64]) -> Vec<f64> {
    let mu = params[0];
    let vol = &params[1..1 + spec.vol_len()];
    let resids: Vec<f64> = y.iter().map(|v| v - mu).collect();
    let bc = backcast(&resids[..fit_len]);
    let mut bounds = variance_bounds(&resids);
    let n = y.len();
    // The recursion one step past the end: a residual of 0, bounds [0, ∞).
    let mut extended = resids.clone();
    extended.push(0.0);
    bounds.push([0.0, f64::INFINITY]);
    let s2 = variance(spec.model, vol, &extended, bc, &bounds);
    (fit_len - 1..n).map(|t| s2[t + 1]).collect()
}

/// A fit: the parameters, their standard errors, and the series at them.
#[derive(Debug, Clone)]
pub struct Fit {
    /// The model and distribution fitted.
    pub spec: Spec,
    /// arch's order: μ, ω, α, (γ), β, (ν).
    pub params: Vec<f64>,
    /// Sandwich standard errors, as arch's `cov_type="robust"`.
    pub std_err: Vec<f64>,
    /// Where the search started (arch's start).
    pub start: Vec<f64>,
    /// Whether the search met a stopping rule.
    pub converged: bool,
    /// The number of returns fitted.
    pub nobs: usize,
    /// The likelihood, σ, z and forecast at the parameters.
    pub at: Filtered,
}

// The search's coordinates: (μ, ω, s, u, (u₂), (ν)).
fn to_params(spec: Spec, theta: &[f64]) -> Vec<f64> {
    let mut p = vec![theta[0], theta[1]];
    let s = theta[2];
    let next = match spec.model {
        Model::Garch => {
            let u = theta[3];
            p.push(s * u);
            p.push(s * (1.0 - u));
            4
        }
        Model::Gjr => {
            let (u1, u2) = (theta[3], theta[4]);
            let arch_part = 2.0 * s * u1; // α + (α + γ)
            let alpha = arch_part * u2;
            let positive = arch_part * (1.0 - u2); // α + γ
            p.push(alpha);
            p.push(positive - alpha);
            p.push(s * (1.0 - u1));
            5
        }
    };
    if spec.dist == Dist::StudentsT {
        p.push(theta[next]);
    }
    p
}

fn from_params(spec: Spec, p: &[f64]) -> Vec<f64> {
    let mut theta = vec![p[0], p[1]];
    let share = |a: f64, b: f64| {
        if b > 0.0 {
            (a / b).clamp(0.0, 1.0)
        } else {
            0.5
        }
    };
    match spec.model {
        Model::Garch => {
            let s = p[2] + p[3];
            theta.push(s.clamp(0.0, 1.0));
            theta.push(share(p[2], s));
        }
        Model::Gjr => {
            let (alpha, gamma, beta) = (p[2], p[3], p[4]);
            let half = alpha + gamma / 2.0;
            let s = half + beta;
            theta.push(s.clamp(0.0, 1.0));
            theta.push(share(half, s));
            theta.push(share(alpha, 2.0 * half));
        }
    }
    if spec.dist == Dist::StudentsT {
        theta.push(p[p.len() - 1]);
    }
    theta
}

/// How many of arch's grid points a fit starts from: its own best and the
/// next best distinct ones. The likelihood can have more than one optimum on
/// the persistence-one boundary: measured 2026-12-13 on 4h ETH, one start
/// reached α 0.16, β 0.84 and arch's α 0.066, β 0.934, 0.18 higher.
pub const STARTS: usize = 6;

/// Fit `spec` to `y` from the `STARTS` best points of arch's grid, keeping
/// the highest likelihood. Fewer than `min_obs` returns, or a value that is
/// not finite, is refused.
pub fn fit(spec: Spec, y: &[f64], min_obs: usize) -> Result<Fit, Refused> {
    if y.len() < min_obs {
        return Err(Refused::new(format!(
            "{} returns, under min_obs={min_obs}: a fat-tailed fit is unstable on so few",
            y.len()
        )));
    }
    if y.len() < 2 {
        return Err(Refused::new(format!(
            "{} returns: a fit needs two or more",
            y.len()
        )));
    }
    if let Some(i) = y.iter().position(|v| !v.is_finite()) {
        return Err(Refused::new(format!("return {i} is not a finite number")));
    }
    let (bc, bounds) = presample(y);
    let starts = starts(spec, y, STARTS);
    let start = starts[0].clone();
    let mean = start[0];
    let resids: Vec<f64> = y.iter().map(|v| v - mean).collect();
    let v = sum::mean(&resids.iter().map(|r| r.abs().powi(2)).collect::<Vec<_>>());
    let n = y.len() as f64;
    let inf = f64::INFINITY;
    let mut lower = vec![-inf, 1e-8 * v, 0.0, 0.0];
    let mut upper = vec![inf, 10.0 * v, 1.0, 1.0];
    if spec.model == Model::Gjr {
        lower.push(0.0);
        upper.push(1.0);
    }
    if spec.dist == Dist::StudentsT {
        lower.push(2.05);
        upper.push(500.0);
    }
    let objective = |theta: &[f64]| {
        let p = to_params(spec, theta);
        let ll = sum::pairwise(&terms(spec, &p, y, bc, &bounds));
        if ll.is_finite() {
            -ll / n
        } else {
            f64::INFINITY
        }
    };
    // From each start, the lowest −ℓ kept; on a tie the earlier start.
    let mut found: Option<optimise::Minimum> = None;
    for from in &starts {
        let mut theta0 = from_params(spec, from);
        for i in 0..theta0.len() {
            theta0[i] = theta0[i].clamp(lower[i], upper[i]);
        }
        let m = optimise::minimise(&objective, &theta0, &lower, &upper, Options::default());
        if found.as_ref().is_none_or(|b| m.f < b.f) {
            found = Some(m);
        }
    }
    let found = found.expect("at least one start");
    let params = to_params(spec, &found.x);
    let at = filter(spec, &params, y);
    let std_err = std_errors(spec, &params, y)?;
    Ok(Fit {
        spec,
        params,
        std_err,
        start,
        converged: found.converged,
        nobs: y.len(),
        at,
    })
}

const EPS: f64 = f64::EPSILON;

/// arch's robust standard errors at `params`: statsmodels' `approx_hess3`
/// of −ℓ over n, inverted, around the covariance of `approx_fprime`'s
/// scores, over n.
pub fn std_errors(spec: Spec, params: &[f64], y: &[f64]) -> Result<Vec<f64>, Refused> {
    let (bc, bounds) = presample(y);
    let k = params.len();
    let nobs = y.len();
    let neg = |p: &[f64]| -sum::pairwise(&terms(spec, p, y, bc, &bounds));
    // approx_hess3: h = ε^(1/4) max(|x|, 0.1).
    let h: Vec<f64> = params
        .iter()
        .map(|x| EPS.powf(1.0 / 4.0) * x.abs().max(0.1))
        .collect();
    let mut hess = nalgebra::DMatrix::<f64>::zeros(k, k);
    let shifted = |i: usize, si: f64, j: usize, sj: f64| {
        let mut p = params.to_vec();
        p[i] += si * h[i];
        p[j] += sj * h[j];
        neg(&p)
    };
    for i in 0..k {
        for j in i..k {
            let v = (shifted(i, 1.0, j, 1.0)
                - shifted(i, 1.0, j, -1.0)
                - (shifted(i, -1.0, j, 1.0) - shifted(i, -1.0, j, -1.0)))
                / (4.0 * (h[i] * h[j]));
            hess[(i, j)] = v;
            hess[(j, i)] = v;
        }
    }
    hess /= nobs as f64;
    let inv = hess.clone().try_inverse().ok_or_else(|| {
        Refused::new("the likelihood's Hessian at the fit is singular: no standard errors")
    })?;
    // approx_fprime, forward: h = ε^(1/2) max(|x|, 0.1), on each term.
    let base: Vec<f64> = terms(spec, params, y, bc, &bounds)
        .iter()
        .map(|v| -v)
        .collect();
    let mut scores = nalgebra::DMatrix::<f64>::zeros(nobs, k);
    for i in 0..k {
        let hi = EPS.powf(1.0 / 2.0) * params[i].abs().max(0.1);
        let mut p = params.to_vec();
        p[i] += hi;
        let moved = terms(spec, &p, y, bc, &bounds);
        for t in 0..nobs {
            scores[(t, i)] = (-moved[t] - base[t]) / hi;
        }
    }
    // np.cov(scores.T): centred, over n − 1.
    let mut cov = nalgebra::DMatrix::<f64>::zeros(k, k);
    let means: Vec<f64> = (0..k)
        .map(|i| sum::mean(scores.column(i).as_slice()))
        .collect();
    for i in 0..k {
        for j in i..k {
            let prods: Vec<f64> = (0..nobs)
                .map(|t| (scores[(t, i)] - means[i]) * (scores[(t, j)] - means[j]))
                .collect();
            let c = sum::pairwise(&prods) / (nobs as f64 - 1.0);
            cov[(i, j)] = c;
            cov[(j, i)] = c;
        }
    }
    let sandwich = &inv * cov * &inv / nobs as f64;
    Ok((0..k).map(|i| sandwich[(i, i)].max(0.0).sqrt()).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_search_coordinates_round_trip() {
        let spec = Spec {
            model: Model::Gjr,
            dist: Dist::StudentsT,
        };
        let p = [0.03, 0.05, 0.04, 0.08, 0.87, 5.0];
        let back = to_params(spec, &from_params(spec, &p));
        for (a, b) in p.iter().zip(&back) {
            assert!((a - b).abs() < 1e-15, "{p:?} -> {back:?}");
        }
        let spec = Spec {
            model: Model::Garch,
            dist: Dist::Normal,
        };
        let p = [0.01, 0.1, 0.07, 0.9];
        let back = to_params(spec, &from_params(spec, &p));
        for (a, b) in p.iter().zip(&back) {
            assert!((a - b).abs() < 1e-15);
        }
    }

    #[test]
    fn persistence_below_one_is_a_bound() {
        let spec = Spec {
            model: Model::Gjr,
            dist: Dist::Normal,
        };
        // s = 1 at its bound, every share at its extremes.
        for (u1, u2) in [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.3, 0.7)] {
            let p = to_params(spec, &[0.0, 0.1, 1.0, u1, u2]);
            assert!((spec.persistence(&p) - 1.0).abs() < 1e-15);
            assert!(p[2] >= 0.0 && p[2] + p[3] >= -1e-15 && p[4] >= 0.0);
        }
    }

    #[test]
    fn a_fit_starts_from_archs_start_and_the_next_best_distinct_points() {
        let y: Vec<f64> = (0..400)
            .map(|i| ((i * 7919) % 211) as f64 / 50.0 - 2.1)
            .collect();
        for model in [Model::Garch, Model::Gjr] {
            let spec = Spec {
                model,
                dist: Dist::StudentsT,
            };
            let s = starts(spec, &y, STARTS);
            assert_eq!(s.len(), STARTS);
            assert_eq!(s[0], starting_values(spec, &y), "arch's own start first");
            for (i, a) in s.iter().enumerate() {
                assert!(s[i + 1..].iter().all(|b| b != a), "distinct");
            }
        }
    }

    #[test]
    fn too_few_returns_are_refused() {
        let spec = Spec {
            model: Model::Garch,
            dist: Dist::StudentsT,
        };
        let e = fit(spec, &[0.1; 120], 500).unwrap_err();
        assert_eq!(
            e.reason,
            "120 returns, under min_obs=500: a fat-tailed fit is unstable on so few"
        );
    }
}
