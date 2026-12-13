//! **Whether the correlation has held, and the tail at the next bar**
//! (`port-fitted-covariance-to-rust`, design D1, D3).
//!
//! galata-research's `gr.models.corr.constancy`, `monitor` and
//! `monitor_critical`, and `py/signals`' filtered historical simulation,
//! held at 1e-12 except where a simulation decides:
//!
//! - [`constancy`]: Engle and Sheppard's (2001) test that the correlation is
//!   constant at R̄. Whitened by R̄^(−½), the off-diagonal products of the
//!   standardised returns are regressed, pairs stacked, on a constant and
//!   their own lags; δ̂ is tested jointly, χ²(lags + 1), with White's
//!   heteroskedasticity-consistent covariance.
//! - [`monitor`]: Wied and Galeano's (2013) sequential monitor of every
//!   pair's correlation after a baseline, Bonferroni over the pairs, against
//!   a critical value given to it.
//! - [`monitor_critical`]: that critical value, simulated from the limit
//!   with this crate's own seeded generator. numpy's stream cannot be
//!   reproduced, so it is held to research's value within three Monte Carlo
//!   standard errors, not at 1e-12 (design D3).
//! - [`fhs`]: VaR and ES of a one-bar log-return loss by filtered historical
//!   simulation: −σ̂·q_α(ẑ), and −σ̂·mean(ẑ | ẑ ≤ q).

use nalgebra::{DMatrix, DVector, SymmetricEigen};
use statrs::distribution::{ChiSquared, ContinuousCDF};

use crate::Refused;
use crate::corr::normalise;
use crate::sum;

/// Python's `{:.3g}`: three significant digits, no trailing zeros.
fn g3(x: f64) -> String {
    if x == 0.0 {
        return "0".into();
    }
    let exp = x.abs().log10().floor() as i32;
    if !(-5..3).contains(&exp) {
        let m = x / 10f64.powi(exp);
        let mut s = format!("{m:.2}");
        if s.contains('.') {
            s = s.trim_end_matches('0').trim_end_matches('.').to_string();
        }
        let sign = if exp < 0 { '-' } else { '+' };
        return format!("{s}e{sign}{:02}", exp.abs());
    }
    let decimals = (2 - exp).max(0) as usize;
    let mut s = format!("{x:.decimals$}");
    if s.contains('.') {
        s = s.trim_end_matches('0').trim_end_matches('.').to_string();
    }
    s
}

/// The constancy test's result.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Constancy {
    /// δ̂′(X′X)(X′Ω̂X)⁻¹(X′X)δ̂.
    pub statistic: f64,
    /// Its χ²(lags + 1) upper tail.
    pub p_value: f64,
    /// The returns tested.
    pub n: usize,
}

/// Engle and Sheppard's test that `z` (T × N) has constant correlation
/// `rbar` (a Q̄ is normalised first), with `lags` lags, robust.
pub fn constancy(z: &DMatrix<f64>, rbar: &DMatrix<f64>, lags: usize) -> Result<Constancy, Refused> {
    let (t_len, n) = (z.nrows(), z.ncols());
    if n < 2 {
        return Err(Refused::new(format!(
            "a constancy test needs two series or more; z has shape ({t_len}, {n})"
        )));
    }
    if lags < 1 {
        return Err(Refused::new(format!("lags={lags}: at least one")));
    }
    if t_len <= lags + 2 {
        return Err(Refused::new(format!(
            "{t_len} returns are too few for {lags} lags"
        )));
    }
    let r = normalise(rbar);
    let eig = SymmetricEigen::new(r);
    let smallest = eig
        .eigenvalues
        .iter()
        .cloned()
        .fold(f64::INFINITY, f64::min);
    if smallest <= 0.0 {
        return Err(Refused::new(format!(
            "rbar is not positive definite (smallest eigenvalue {})",
            g3(smallest)
        )));
    }
    let v = &eig.eigenvectors;
    let w = DMatrix::from_diagonal(&eig.eigenvalues.map(|x| x.powf(-0.5)));
    let whiten = v * w * v.transpose();
    let u = z * whiten;
    let pairs: Vec<(usize, usize)> = (0..n)
        .flat_map(|i| (i + 1..n).map(move |j| (i, j)))
        .collect();
    let y = DMatrix::from_fn(t_len, pairs.len(), |t, p| {
        u[(t, pairs[p].0)] * u[(t, pairs[p].1)]
    });
    let rows = t_len - lags;
    let total = rows * pairs.len();
    let mut regressand = Vec::with_capacity(total);
    let mut x = DMatrix::<f64>::zeros(total, lags + 1);
    for p in 0..pairs.len() {
        for t in 0..rows {
            let row = p * rows + t;
            regressand.push(y[(lags + t, p)]);
            x[(row, 0)] = 1.0;
            for k in 1..=lags {
                x[(row, k)] = y[(lags - k + t, p)];
            }
        }
    }
    let regressand = DVector::from_vec(regressand);
    let xtx = x.transpose() * &x;
    let delta = xtx
        .clone()
        .lu()
        .solve(&(x.transpose() * &regressand))
        .ok_or_else(|| Refused::new("the constancy regression's design is singular"))?;
    let e = &regressand - &x * &delta;
    let weighted = DMatrix::from_fn(total, lags + 1, |i, j| x[(i, j)] * (e[i] * e[i]));
    let meat = weighted.transpose() * &x;
    let inner = meat
        .lu()
        .solve(&(&xtx * &delta))
        .ok_or_else(|| Refused::new("the constancy test's covariance is singular"))?;
    let statistic = delta.dot(&(&xtx * inner));
    let chi = ChiSquared::new((lags + 1) as f64).expect("positive degrees of freedom");
    Ok(Constancy {
        statistic,
        p_value: chi.sf(statistic),
        n: t_len,
    })
}

/// The monitor's shortest baseline (research's `MONITOR_MIN_BASELINE`).
pub const MIN_BASELINE: usize = 500;

/// What the monitor found.
#[derive(Debug, Clone, PartialEq)]
pub struct Monitor {
    /// Whether any pair crossed.
    pub alarm: bool,
    /// The k of the earliest crossing (1-based), if any.
    pub first: Option<usize>,
    /// The pair that crossed first.
    pub pair: Option<(usize, usize)>,
    /// Where that pair's correlation changed, estimated from the monitored
    /// returns alone (k̂, 1-based within them).
    pub change: Option<usize>,
    /// The largest |Vₖ| / (c·w(k/m)) over every pair: ≥ 1 is an alarm.
    pub ratio: f64,
    /// Each pair's largest ratio, in the order (0,1), (0,2) … (1,2) ….
    pub pairs: Vec<((usize, usize), f64)>,
    /// The critical value used.
    pub critical: f64,
    /// The baseline's length.
    pub m: usize,
    /// The returns monitored.
    pub k: usize,
}

fn mean(a: &[f64]) -> f64 {
    sum::mean(a)
}

fn pearson(x: &[f64], y: &[f64]) -> f64 {
    let (mx, my) = (mean(x), mean(y));
    let xc: Vec<f64> = x.iter().map(|v| v - mx).collect();
    let yc: Vec<f64> = y.iter().map(|v| v - my).collect();
    let xy: Vec<f64> = xc.iter().zip(&yc).map(|(a, b)| a * b).collect();
    let xx: Vec<f64> = xc.iter().map(|a| a * a).collect();
    let yy: Vec<f64> = yc.iter().map(|a| a * a).collect();
    sum::pairwise(&xy) / (sum::pairwise(&xx) * sum::pairwise(&yy)).sqrt()
}

fn running_pearson(x: &[f64], y: &[f64]) -> Vec<f64> {
    let (mut sx, mut sy, mut sxx, mut syy, mut sxy) = (0.0, 0.0, 0.0, 0.0, 0.0);
    let mut out = Vec::with_capacity(x.len());
    for k in 0..x.len() {
        sx += x[k];
        sy += y[k];
        sxx += x[k] * x[k];
        syy += y[k] * y[k];
        sxy += x[k] * y[k];
        let n = (k + 1) as f64;
        if k + 1 < 2 {
            out.push(f64::NAN);
            continue;
        }
        let cov = sxy / n - sx * sy / (n * n);
        out.push(cov / ((sxx / n - (sx / n) * (sx / n)) * (syy / n - (sy / n) * (sy / n))).sqrt());
    }
    out
}

/// D̂ of Wied, Krämer and Dehling (2012, App. A.1).
fn wkd_scale(x: &[f64], y: &[f64]) -> Result<f64, Refused> {
    let r = x.len();
    let rf = r as f64;
    let (mx, my) = (mean(x), mean(y));
    let xx: Vec<f64> = x.iter().map(|v| v * v).collect();
    let yy: Vec<f64> = y.iter().map(|v| v * v).collect();
    let xy: Vec<f64> = x.iter().zip(y).map(|(a, b)| a * b).collect();
    let (mxx, myy, mxy) = (mean(&xx), mean(&yy), mean(&xy));
    let (sx2, sy2, sxy) = (mxx - mx * mx, myy - my * my, mxy - mx * my);
    let (sx, sy) = (sx2.sqrt(), sy2.sqrt());
    let root = rf.sqrt();
    let u = DMatrix::from_fn(r, 5, |t, c| {
        (match c {
            0 => xx[t] - mxx,
            1 => yy[t] - myy,
            2 => x[t] - mx,
            3 => y[t] - my,
            _ => xy[t] - mxy,
        }) / root
    });
    let mut d1 = u.transpose() * &u;
    let band = ((rf.ln()) as i64).max(1) as usize;
    for h in 1..band {
        let a = u.rows(h, r - h);
        let b = u.rows(0, r - h);
        let g = a.transpose() * b;
        let w = 1.0 - h as f64 / band as f64;
        d1 += (&g + g.transpose()) * w;
    }
    let d = |i: usize, j: usize| d1[(i - 1, j - 1)];
    let e11 = d(1, 1) - 4.0 * mx * d(1, 3) + 4.0 * mx.powi(2) * d(3, 3);
    let e12 = d(1, 2) - 2.0 * mx * d(2, 3) - 2.0 * my * d(1, 4) + 4.0 * mx * my * d(3, 4);
    let e22 = d(2, 2) - 4.0 * my * d(2, 4) + 4.0 * my.powi(2) * d(4, 4);
    let e13 = -my * d(1, 3) + 2.0 * mx * my * d(3, 3) - mx * d(1, 4)
        + 2.0 * mx.powi(2) * d(3, 4)
        + d(1, 5)
        - 2.0 * mx * d(3, 5);
    let e23 = -my * d(2, 3) + 2.0 * mx * my * d(4, 4) - mx * d(2, 4)
        + 2.0 * my.powi(2) * d(3, 4)
        + d(2, 5)
        - 2.0 * my * d(4, 5);
    let e33 = my.powi(2) * d(3, 3) + 2.0 * mx * my * d(3, 4) - 2.0 * my * d(3, 5)
        + mx.powi(2) * d(4, 4)
        + d(5, 5)
        - 2.0 * mx * d(4, 5);
    let e = DMatrix::from_row_slice(3, 3, &[e11, e12, e13, e12, e22, e23, e13, e23, e33]);
    let d3 = DVector::from_vec(vec![
        -0.5 * (sxy / sy) * sx.powi(-3),
        -0.5 * (sxy / sx) * sy.powi(-3),
        1.0 / (sx * sy),
    ]);
    let var = d3.dot(&(&e * &d3));
    // A NaN is not positive either.
    if var.is_nan() || var <= 0.0 {
        return Err(Refused::new(
            "the correlation's long-run variance over the baseline is not positive",
        ));
    }
    Ok(var.powf(-0.5))
}

fn change_point(running: &[f64], tau: usize) -> Option<usize> {
    if tau < 3 {
        return None;
    }
    let root = (tau as f64).sqrt();
    let anchor = running[tau - 2];
    let mut best: Option<(f64, usize)> = None;
    for j in 1..tau {
        let mut d = (j as f64 / root) * (running[j - 1] - anchor).abs();
        if d.is_nan() {
            d = -1.0;
        }
        if best.is_none_or(|(b, _)| d > b) {
            best = Some((d, j));
        }
    }
    best.map(|(_, j)| j)
}

/// Wied and Galeano's monitor of `z` (n × N): rows 1…m the baseline, the
/// rest monitored up to ⌊mT⌋, each pair at α / pairs, against `critical`
/// (from [`monitor_critical`] at α / pairs, `t_ratio` and `gamma`).
pub fn monitor(
    z: &DMatrix<f64>,
    m: usize,
    t_ratio: f64,
    gamma: f64,
    critical: f64,
) -> Result<Monitor, Refused> {
    let (n, width) = (z.nrows(), z.ncols());
    if width < 2 {
        return Err(Refused::new(format!(
            "a monitor needs two series or more; z has shape ({n}, {width})"
        )));
    }
    if m < MIN_BASELINE {
        return Err(Refused::new(format!(
            "a baseline of {m} returns is too short to monitor from (under {MIN_BASELINE})"
        )));
    }
    let k_max = (n - m).min((m as f64 * t_ratio) as usize);
    if k_max < 2 {
        return Err(Refused::new(format!(
            "{} returns since the baseline: a monitor needs two or more",
            n - m
        )));
    }
    let col = |j: usize, from: usize, len: usize| -> Vec<f64> {
        (from..from + len).map(|t| z[(t, j)]).collect()
    };
    let root_m = (m as f64).sqrt();
    let w: Vec<f64> = (1..=k_max)
        .map(|k| {
            let b = k as f64 / m as f64;
            (1.0 + b) * (b / (1.0 + b)).powf(gamma).max(1e-10)
        })
        .collect();
    let mut pairs = Vec::new();
    let (mut first, mut first_pair, mut change) = (None::<usize>, None, None);
    for i in 0..width {
        for j in i + 1..width {
            let (x, y) = (col(i, 0, m), col(j, 0, m));
            let scale = wkd_scale(&x, &y)?;
            let after = running_pearson(&col(i, m, k_max), &col(j, m, k_max));
            let base = pearson(&x, &y);
            let mut top = f64::NEG_INFINITY;
            let mut crossed = None;
            for k in 1..=k_max {
                let mut v = (scale * (k as f64 / root_m) * (after[k - 1] - base)).abs()
                    / (critical * w[k - 1]);
                if v.is_nan() {
                    v = 0.0;
                }
                top = top.max(v);
                if crossed.is_none() && v > 1.0 {
                    crossed = Some(k);
                }
            }
            pairs.push(((i, j), top));
            if let Some(k) = crossed
                && first.is_none_or(|f| k < f)
            {
                first = Some(k);
                first_pair = Some((i, j));
                change = change_point(&after, k);
            }
        }
    }
    let ratio = pairs
        .iter()
        .map(|(_, v)| *v)
        .fold(f64::NEG_INFINITY, f64::max);
    Ok(Monitor {
        alarm: first.is_some(),
        first,
        pair: first_pair,
        change,
        ratio,
        pairs,
        critical,
        m,
        k: k_max,
    })
}

/// xoshiro256++, seeded through splitmix64: a small, fixed generator, so the
/// critical value is the same on every machine.
struct Generator {
    s: [u64; 4],
    spare: Option<f64>,
}

impl Generator {
    fn new(seed: u64) -> Generator {
        let mut x = seed;
        let mut next = || {
            x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        Generator {
            s: [next(), next(), next(), next()],
            spare: None,
        }
    }

    fn next_u64(&mut self) -> u64 {
        let s = &mut self.s;
        let result = s[0].wrapping_add(s[3]).rotate_left(23).wrapping_add(s[0]);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        result
    }

    /// Uniform on (0, 1].
    fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 1.0) * (1.0 / 9_007_199_254_740_992.0)
    }

    /// A standard normal, by Box and Muller.
    fn normal(&mut self) -> f64 {
        if let Some(v) = self.spare.take() {
            return v;
        }
        let (u1, u2) = (self.uniform(), self.uniform());
        let r = (-2.0 * u1.ln()).sqrt();
        let (s, c) = (2.0 * std::f64::consts::PI * u2).sin_cos();
        self.spare = Some(r * s);
        r * c
    }
}

/// The monitor's critical value c: the (1 − α) quantile of
/// (T/(1+T))^(½−γ)·sup |W(s)| / max{s^γ, ε((T+1)/T)^γ} over `paths` Brownian
/// paths of `points` steps, seeded (Wied and Galeano 2013, Eqs. 4–7).
/// Research's defaults: 20,000 paths, 10,000 points, ε = 1e-10.
pub fn monitor_critical(
    alpha: f64,
    t_ratio: f64,
    gamma: f64,
    paths: usize,
    points: usize,
    seed: u64,
) -> Result<f64, Refused> {
    if !(0.0..0.5).contains(&gamma) {
        return Err(Refused::new(format!(
            "gamma={gamma}: the monitor needs 0 ≤ γ < ½"
        )));
    }
    let eps = 1e-10;
    let floor_min = eps * ((t_ratio + 1.0) / t_ratio).powf(gamma);
    let floor: Vec<f64> = (1..=points)
        .map(|k| (k as f64 / points as f64).powf(gamma).max(floor_min))
        .collect();
    let root = (points as f64).sqrt();
    let mut rng = Generator::new(seed);
    let mut sups = Vec::with_capacity(paths);
    for _ in 0..paths {
        let mut w = 0.0;
        let mut top = 0.0f64;
        for f in &floor {
            w += rng.normal();
            top = top.max((w / root).abs() / f);
        }
        sups.push(top);
    }
    Ok((t_ratio / (1.0 + t_ratio)).powf(0.5 - gamma) * sum::quantile(&sups, 1.0 - alpha))
}

/// One instrument's tail at the next bar.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tail {
    /// σ̂ of the next bar.
    pub sigma_next: f64,
    /// −σ̂·q₀.₀₁(ẑ).
    pub var_99: f64,
    /// −σ̂·q₀.₀₂₅(ẑ).
    pub var_975: f64,
    /// −σ̂·mean(ẑ | ẑ ≤ q₀.₀₂₅).
    pub es_975: f64,
    /// ES 97.5% over VaR 99%; none when VaR 99% is not a loss.
    pub es_to_var: Option<f64>,
}

/// Filtered historical simulation from standardised residuals `z` and the
/// next bar's variance. Fewer than `min` residuals, or a variance that is
/// not a positive number, is refused in `py/signals`' words.
pub fn fhs(z: &[f64], variance: f64, min: usize) -> Result<Tail, Refused> {
    if z.len() < min {
        return Err(Refused::new(format!(
            "{} standardised residuals, under {min}",
            z.len()
        )));
    }
    if !variance.is_finite() || variance <= 0.0 {
        return Err(Refused::new("no variance forecast for the next bar"));
    }
    let sd = variance.sqrt();
    let (q99, q975) = (sum::quantile(z, 0.01), sum::quantile(z, 0.025));
    let below: Vec<f64> = z.iter().copied().filter(|v| *v <= q975).collect();
    let (var_99, var_975, es_975) = (-sd * q99, -sd * q975, -sd * sum::mean(&below));
    Ok(Tail {
        sigma_next: sd,
        var_99,
        var_975,
        es_975,
        es_to_var: if var_99 > 0.0 {
            Some(es_975 / var_99)
        } else {
            None
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn three_significant_digits_as_python_writes_them() {
        assert_eq!(g3(-0.0123456), "-0.0123");
        assert_eq!(g3(1.5), "1.5");
        assert_eq!(g3(-2.3e-7), "-2.3e-07");
        assert_eq!(g3(1234.0), "1.23e+03");
    }

    #[test]
    fn the_generator_repeats() {
        let a: Vec<f64> = {
            let mut g = Generator::new(7);
            (0..5).map(|_| g.normal()).collect()
        };
        let b: Vec<f64> = {
            let mut g = Generator::new(7);
            (0..5).map(|_| g.normal()).collect()
        };
        assert_eq!(a, b);
    }

    #[test]
    fn too_few_residuals_for_the_tail() {
        let e = fhs(&vec![0.1; 900], 1e-4, 1000).unwrap_err();
        assert_eq!(e.reason, "900 standardised residuals, under 1000");
    }
}
