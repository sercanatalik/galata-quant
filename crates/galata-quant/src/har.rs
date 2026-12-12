//! **HAR and HARQ: realized variance forecast from its own recent averages,
//! on the walk-forward schedule** (`port-realvol-to-rust`).
//!
//! Levels, one direct regression per horizon and target (Corsi 2009;
//! Bollerslev, Patton and Quaedvlieg 2016). The buckets are whole ones in
//! order, holes bridged: bucket s is row s, whatever its date.
//!
//! - **HAR** regresses on 1, RVₛ and the means of the last w and the last m
//!   RV (each over the buckets there are, where fewer than w or m precede).
//! - **HARQ** adds RVₛ·(√RQₛ − the training rows' mean √RQ): a noisily
//!   measured RV gets less weight.
//!
//! At horizon h a row s is regressed twice: on RV at s + h (the h-th bucket
//! ahead) and on the sum of RV over s + 1 … s + h (what realized variance
//! over those buckets is scored against).
//!
//! **No target from the future.** Parameters are re-estimated at every
//! origin, on every usable bucket before it (an expanding window from row
//! m − 1, the first with a whole monthly mean). At a refit at bucket r,
//! bucket s trains the horizon-h regressions only if s + h ≤ r: its whole
//! target is known at r's close.
//!
//! **The insanity filter.** A forecast outside the range of its regression's
//! training targets is replaced by their mean, and the row says so in
//! `filtered` (which speaks of the h-th bucket's forecast, not the sum's).
//!
//! galata-research's `gr.models.vol.har` is the oracle, on
//! `testdata/signals/har.json`. It solves with an SVD and this with a pivoted
//! QR (`matrix::least_squares`), so a forecast agrees with it to about the
//! design's condition number times machine precision, not to the last digit.
//! The other variants there (SHAR, the jump models, weighted least squares, a
//! rolling window, a refit every k origins) are not ported: no signal uses
//! them.

use nalgebra::DMatrix;

use crate::Refused;
use crate::matrix::least_squares;

/// Which regressors the design holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Model {
    /// 1, RV, the weekly mean, the monthly mean.
    Har,
    /// HAR's, and RV·(√RQ − the training mean of √RQ).
    Harq,
}

impl Model {
    /// The model by galata-research's name for it.
    pub fn named(name: &str) -> Result<Model, Refused> {
        match name {
            "har" => Ok(Model::Har),
            "harq" => Ok(Model::Harq),
            other => Err(Refused::new(format!(
                "model='{other}' is not one of har, harq"
            ))),
        }
    }

    /// galata-research's name for the model.
    pub fn name(self) -> &'static str {
        match self {
            Model::Har => "har",
            Model::Harq => "harq",
        }
    }
}

/// One origin's forecast at one horizon.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Forecast {
    /// The origin: the row of the bucket at whose close the forecast is made.
    pub origin: usize,
    /// The horizon, in buckets.
    pub h: usize,
    /// The forecast RV of the h-th bucket after the origin.
    pub variance: f64,
    /// The forecast sum of RV over the h buckets after the origin.
    pub cum_variance: f64,
    /// Whether `variance` was outside its training targets' range and is
    /// their mean.
    pub filtered: bool,
}

/// The mean of the last `width` values at each row, over the rows there are
/// where fewer precede.
pub fn trailing_mean(values: &[f64], width: usize) -> Vec<f64> {
    (0..values.len())
        .map(|i| {
            let from = (i + 1).saturating_sub(width);
            values[from..=i].iter().sum::<f64>() / (i + 1 - from) as f64
        })
        .collect()
}

/// The columns a design is built from: each row's RV, its trailing means and
/// √RQ.
struct Columns<'a> {
    model: Model,
    rv: &'a [f64],
    weekly: Vec<f64>,
    monthly: Vec<f64>,
    sqrt_rq: Vec<f64>,
}

impl Columns<'_> {
    /// The design of `rows`, with √RQ centred on `q_mean`.
    fn design(&self, rows: std::ops::Range<usize>, q_mean: f64) -> DMatrix<f64> {
        let width = match self.model {
            Model::Har => 4,
            Model::Harq => 5,
        };
        DMatrix::from_fn(rows.len(), width, |i, j| {
            let s = rows.start + i;
            match (self.model, j) {
                (_, 0) => 1.0,
                (_, 1) => self.rv[s],
                (Model::Harq, 2) => self.rv[s] * (self.sqrt_rq[s] - q_mean),
                (Model::Har, 2) | (Model::Harq, 3) => self.weekly[s],
                _ => self.monthly[s],
            }
        })
    }
}

/// The design the horizon-`h` regressions are fitted on at a refit at row
/// `origin`: rows `lags[2] − 1 ..= origin − h`. For measuring its condition
/// number; `walk` builds the same one.
pub fn training_design(
    model: Model,
    rv: &[f64],
    rq: &[f64],
    origin: usize,
    h: usize,
    lags: [usize; 3],
) -> Result<DMatrix<f64>, Refused> {
    let columns = columns(model, rv, rq, lags)?;
    let lo = lags[2] - 1;
    if origin >= rv.len() || h == 0 || origin + 1 < lo + h {
        return Err(Refused::new(format!(
            "no row trains horizon {h} at bucket {origin}"
        )));
    }
    let train = lo..origin + 1 - h;
    let q_mean = mean(&columns.sqrt_rq[train.clone()]);
    Ok(columns.design(train, q_mean))
}

fn columns<'a>(
    model: Model,
    rv: &'a [f64],
    rq: &[f64],
    lags: [usize; 3],
) -> Result<Columns<'a>, Refused> {
    let [day, w, m] = lags;
    if day != 1 || w < 1 || m < 1 {
        return Err(Refused::new(format!(
            "lags=({day}, {w}, {m}): the first is the bucket itself and each mean spans at least one"
        )));
    }
    let sqrt_rq = match model {
        Model::Har => vec![1.0; rv.len()],
        Model::Harq => {
            if rq.len() != rv.len() {
                return Err(Refused::new(format!(
                    "{} buckets of RV and {} of RQ",
                    rv.len(),
                    rq.len()
                )));
            }
            rq.iter().map(|q| q.sqrt()).collect()
        }
    };
    Ok(Columns {
        model,
        rv,
        weekly: trailing_mean(rv, w),
        monthly: trailing_mean(rv, m),
        sqrt_rq,
    })
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

/// The forecasts from every origin `first ..` of `rv`, at each of
/// `horizons`: by origin, then by horizon.
///
/// `rv` and `rq` are the whole buckets in order (`rq` is read by HARQ alone).
/// `first` is the row of the first origin, at or after `lags[2] − 1`.
/// `min_obs` is the least the first refit may train on at horizon 1.
///
/// Refused: a horizon under 1, no origin, a first refit under `min_obs`
/// training rows, any regression with under five, and a training design
/// without full rank.
pub fn walk(
    model: Model,
    rv: &[f64],
    rq: &[f64],
    first: usize,
    horizons: &[usize],
    lags: [usize; 3],
    min_obs: usize,
) -> Result<Vec<Forecast>, Refused> {
    let mut hs = horizons.to_vec();
    hs.sort_unstable();
    hs.dedup();
    if hs.first().is_none_or(|h| *h < 1) {
        return Err(Refused::new(format!(
            "horizons={horizons:?}: each must be a whole number of buckets ≥ 1"
        )));
    }
    let columns = columns(model, rv, rq, lags)?;
    let n = rv.len();
    let lo = lags[2] - 1;
    if first < lo || first >= n {
        return Err(Refused::new(format!(
            "the first origin is bucket {first} of {n}, and the first usable one is {lo}"
        )));
    }
    // cum[i] = Σ rv[..i], so Σ rv[s + 1 ..= s + h] = cum[s + h + 1] − cum[s + 1].
    let mut cum = Vec::with_capacity(n + 1);
    cum.push(0.0);
    for v in rv {
        cum.push(cum[cum.len() - 1] + v);
    }
    let mut out = Vec::with_capacity((n - first) * hs.len());
    for r in first..n {
        for &h in &hs {
            // s + h ≤ r: the target is known at r's close.
            let size = (r + 1).saturating_sub(lo + h);
            if h == 1 && r == first && size < min_obs {
                return Err(Refused::new(format!(
                    "the first refit trains on {size} buckets, under min_obs={min_obs}"
                )));
            }
            if size < 5 {
                return Err(Refused::new(format!(
                    "the refit at bucket {r} has {size} training rows at h={h}"
                )));
            }
            let train = lo..lo + size;
            let q_mean = mean(&columns.sqrt_rq[train.clone()]);
            let x_train = columns.design(train.clone(), q_mean);
            let x_new = columns.design(r..r + 1, q_mean);
            let point: Vec<f64> = train.clone().map(|s| rv[s + h]).collect();
            let sum: Vec<f64> = train.map(|s| cum[s + h + 1] - cum[s + 1]).collect();
            let (variance, filtered) = forecast(&x_train, &x_new, &point)?;
            let (cum_variance, _) = forecast(&x_train, &x_new, &sum)?;
            out.push(Forecast {
                origin: r,
                h,
                variance,
                cum_variance,
                filtered,
            });
        }
    }
    Ok(out)
}

/// The fitted value at the one row of `x_new`, replaced by the training
/// targets' mean when it falls outside their range, and whether it was.
fn forecast(
    x_train: &DMatrix<f64>,
    x_new: &DMatrix<f64>,
    target: &[f64],
) -> Result<(f64, bool), Refused> {
    let beta = least_squares(x_train, target)?;
    let f: f64 = beta
        .iter()
        .enumerate()
        .map(|(j, b)| x_new[(0, j)] * b)
        .sum();
    let (lo, hi) = target
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), y| {
            (lo.min(*y), hi.max(*y))
        });
    let bad = f < lo || f > hi;
    Ok((if bad { mean(target) } else { f }, bad))
}

/// Mean QLIKE, y/f − ln(y/f) − 1 over the pairs: zero for a perfect forecast
/// (Patton 2011). `None` with no pair.
pub fn qlike(forecast: &[f64], realized: &[f64]) -> Option<f64> {
    if forecast.is_empty() || forecast.len() != realized.len() {
        return None;
    }
    let total: f64 = forecast
        .iter()
        .zip(realized)
        .map(|(f, y)| {
            let ratio = y / f;
            ratio - ratio.ln() - 1.0
        })
        .sum();
    Some(total / forecast.len() as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A positive series with persistence, from a fixed recurrence.
    fn series(n: usize) -> (Vec<f64>, Vec<f64>) {
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut rv = Vec::with_capacity(n);
        let mut level = 4e-4;
        for _ in 0..n {
            level = 0.9 * level + 0.1 * 4e-4 * (0.2 + 1.6 * next());
            rv.push(level * (0.5 + next()));
        }
        let rq = rv.iter().map(|v| 2.0 * v * v * (0.5 + next())).collect();
        (rv, rq)
    }

    #[test]
    fn a_trailing_mean_spans_what_there_is() {
        assert_eq!(
            trailing_mean(&[1.0, 3.0, 5.0, 7.0], 2),
            vec![1.0, 2.0, 4.0, 6.0]
        );
        assert_eq!(trailing_mean(&[2.0, 4.0], 7), vec![2.0, 3.0]);
    }

    #[test]
    fn no_target_from_the_future() {
        // At a refit at bucket r, the latest training row at horizon 7 is
        // r − 7: its seven following buckets have all closed.
        let (rv, rq) = series(200);
        let x = training_design(Model::Harq, &rv, &rq, 150, 7, [1, 7, 30]).unwrap();
        assert_eq!(x.nrows(), 150 - 7 - 29 + 1);
        assert_eq!(x[(x.nrows() - 1, 1)], rv[143]);
        let x = training_design(Model::Harq, &rv, &rq, 150, 1, [1, 7, 30]).unwrap();
        assert_eq!(x[(x.nrows() - 1, 1)], rv[149]);
    }

    #[test]
    fn a_forecast_does_not_move_with_what_follows_its_origin() {
        let (rv, rq) = series(220);
        let whole = walk(Model::Harq, &rv, &rq, 150, &[1, 7], [1, 7, 30], 100).unwrap();
        let cut = walk(
            Model::Harq,
            &rv[..181],
            &rq[..181],
            150,
            &[1, 7],
            [1, 7, 30],
            100,
        )
        .unwrap();
        assert_eq!(cut.len(), 31 * 2);
        assert_eq!(&whole[..cut.len()], &cut[..]);
        // And it does move with its own origin's bucket.
        let mut moved = rv.clone();
        moved[150] *= 3.0;
        let other = walk(Model::Harq, &moved, &rq, 150, &[1], [1, 7, 30], 100).unwrap();
        assert_ne!(other[0].variance, whole[0].variance);
    }

    #[test]
    fn a_negative_forecast_is_filtered() {
        // RV alternates low and high, so the fitted line falls as the last
        // bucket's RV rises. The origin's RV is four times any before it: the
        // line gives a variance below zero, under every training target.
        let n = 150;
        let mut rv: Vec<f64> = (0..n)
            .map(|i| (if i % 2 == 0 { 1e-4 } else { 5e-4 }) * (1.0 + 0.01 * ((i * 7 % 11) as f64)))
            .collect();
        rv[n - 1] = 2e-3;
        let x = training_design(Model::Har, &rv, &[], n - 1, 1, [1, 7, 30]).unwrap();
        let targets = &rv[30..n];
        let beta = least_squares(&x, targets).unwrap();
        let raw = beta[0]
            + beta[1] * rv[n - 1]
            + beta[2] * trailing_mean(&rv, 7)[n - 1]
            + beta[3] * trailing_mean(&rv, 30)[n - 1];
        assert!(raw < 0.0, "the unfiltered forecast is {raw}");
        let f = walk(Model::Har, &rv, &[], n - 1, &[1], [1, 7, 30], 100).unwrap();
        assert!(f[0].filtered);
        assert_eq!(f[0].variance, mean(targets));
    }

    #[test]
    fn a_forecast_inside_its_training_range_is_kept() {
        let (rv, rq) = series(200);
        let f = walk(Model::Harq, &rv, &rq, 150, &[1, 7], [1, 7, 30], 100).unwrap();
        assert!(f.iter().any(|row| !row.filtered));
        for row in f.iter().filter(|row| !row.filtered && row.h == 1) {
            let targets = &rv[30..=row.origin];
            let lo = targets.iter().copied().fold(f64::INFINITY, f64::min);
            let hi = targets.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            assert!(row.variance >= lo && row.variance <= hi);
        }
    }

    #[test]
    fn the_first_refit_needs_min_obs_rows() {
        let (rv, rq) = series(140);
        // Rows 29 ..= 127 train horizon 1 at origin 128: 99 of them.
        let e = walk(Model::Harq, &rv, &rq, 128, &[1, 7], [1, 7, 30], 100).unwrap_err();
        assert_eq!(
            e.reason,
            "the first refit trains on 99 buckets, under min_obs=100"
        );
        // And exactly at the minimum it fits.
        let f = walk(Model::Harq, &rv, &rq, 129, &[1, 7], [1, 7, 30], 100).unwrap();
        assert_eq!(f.len(), 11 * 2);
        assert_eq!((f[0].origin, f[0].h, f[1].h), (129, 1, 7));
    }

    #[test]
    fn a_regression_under_five_rows_is_refused() {
        let (rv, rq) = series(60);
        let e = walk(Model::Harq, &rv, &rq, 35, &[1, 7], [1, 7, 30], 1).unwrap_err();
        assert_eq!(
            e.reason,
            "the refit at bucket 35 has 0 training rows at h=7"
        );
    }

    #[test]
    fn bad_arguments_are_refused() {
        let (rv, rq) = series(200);
        let e = walk(Model::Harq, &rv, &rq, 150, &[0, 1], [1, 7, 30], 100).unwrap_err();
        assert_eq!(
            e.reason,
            "horizons=[0, 1]: each must be a whole number of buckets ≥ 1"
        );
        let e = walk(Model::Harq, &rv, &rq, 200, &[1], [1, 7, 30], 100).unwrap_err();
        assert_eq!(
            e.reason,
            "the first origin is bucket 200 of 200, and the first usable one is 29"
        );
        let e = walk(Model::Harq, &rv, &rq[..10], 150, &[1], [1, 7, 30], 100).unwrap_err();
        assert_eq!(e.reason, "200 buckets of RV and 10 of RQ");
        assert_eq!(
            Model::named("shar").unwrap_err().reason,
            "model='shar' is not one of har, harq"
        );
        assert_eq!(Model::named("harq").unwrap().name(), "harq");
    }

    #[test]
    fn qlike_is_zero_for_a_perfect_forecast() {
        assert_eq!(qlike(&[2.0, 3.0], &[2.0, 3.0]), Some(0.0));
        let q = qlike(&[1.0], &[2.0]).unwrap();
        assert!((q - (2.0 - 2.0f64.ln() - 1.0)).abs() < 1e-15);
        assert_eq!(qlike(&[], &[]), None);
    }
}
