//! **Robust statistics of a sample**: the median and MAD behind a robust z,
//! a quantile by nearest rank, and means and quantiles weighted by how long
//! each value stood (`port-ten-signals-to-rust`).
//!
//! galata-datawatch's signal calculators each wrote these for themselves in
//! Python (`activity`, `basis`, `cascade`, `liquidity`); they are one
//! implementation here, held to that Python on `testdata/signals/robust.json`.
//!
//! Each function follows the library result the Python gave, not a textbook's:
//!
//! - the **median** of an even count is the mean of the two middle values;
//! - [`quantile_nearest`] is polars' `Series.quantile` with its default
//!   interpolation: the value at rank `(n − 1)·q`, a rank exactly between two
//!   values taking the upper;
//! - [`share_quantile`] and [`running_quantile`] are two readings of a
//!   weighted quantile that differ only in how the comparison is rounded
//!   (cumulative share against `q`, running weight against `q × total`), kept
//!   apart because the signals that used each have stored history.
//!
//! Weights are whole numbers (microseconds a value stood), so their sums are
//! exact.

/// What a MAD is multiplied by to estimate a normal's standard deviation.
pub const MAD_SCALE: f64 = 1.4826;

fn sorted(values: &[f64]) -> Vec<f64> {
    let mut out = values.to_vec();
    out.sort_by(f64::total_cmp);
    out
}

fn middle(ordered: &[f64]) -> Option<f64> {
    let n = ordered.len();
    match n {
        0 => None,
        _ if n % 2 == 1 => Some(ordered[n / 2]),
        _ => Some((ordered[n / 2 - 1] + ordered[n / 2]) / 2.0),
    }
}

/// The median: the middle value, or the mean of the two middle values of an
/// even count. `None` for no values.
pub fn median(values: &[f64]) -> Option<f64> {
    middle(&sorted(values))
}

/// The median and [`MAD_SCALE`] × the median absolute deviation from it.
/// `None` for no values, **and when the MAD is zero**: more than half the
/// values are one value, and nothing can be scaled by that.
pub fn location_scale(values: &[f64]) -> Option<(f64, f64)> {
    let center = median(values)?;
    let deviations: Vec<f64> = values.iter().map(|v| (v - center).abs()).collect();
    let mad = median(&deviations)?;
    (mad > 0.0).then_some((center, MAD_SCALE * mad))
}

/// `x` as a robust z against `values`: `(x − median) / (1.4826 × MAD)`.
/// `None` where [`location_scale`] is.
pub fn robust_z(x: f64, values: &[f64]) -> Option<f64> {
    location_scale(values).map(|(center, scale)| (x - center) / scale)
}

/// The share of `values` strictly below `x`: a percentile rank. `None` for no
/// values.
pub fn share_below(x: f64, values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    Some(values.iter().filter(|v| **v < x).count() as f64 / values.len() as f64)
}

/// The value at rank `(n − 1)·q` of the sorted values, the nearest rank, a
/// rank exactly between two taking the upper. `None` for no values.
pub fn quantile_nearest(values: &[f64], q: f64) -> Option<f64> {
    let ordered = sorted(values);
    if ordered.is_empty() {
        return None;
    }
    // Half-way goes up: 0.5 is rank 1 of two values.
    let index = ((ordered.len() - 1) as f64 * q).round();
    Some(ordered[(index as usize).min(ordered.len() - 1)])
}

/// Σ value × weight / Σ weight.
pub fn weighted_mean(values: &[f64], weights: &[i64]) -> f64 {
    let total: i64 = weights.iter().sum();
    let sum: f64 = values.iter().zip(weights).map(|(v, w)| v * *w as f64).sum();
    sum / total as f64
}

/// The weighted mean of the values clipped to their own `low` and `high`
/// quantiles ([`quantile_nearest`], unweighted). `None` for no values.
pub fn winsorised_mean(values: &[f64], weights: &[i64], low: f64, high: f64) -> Option<f64> {
    let (lo, hi) = (
        quantile_nearest(values, low)?,
        quantile_nearest(values, high)?,
    );
    let clipped: Vec<f64> = values.iter().map(|v| v.max(lo).min(hi)).collect();
    Some(weighted_mean(&clipped, weights))
}

fn by_value(values: &[f64], weights: &[i64]) -> Vec<(f64, i64)> {
    let mut pairs: Vec<(f64, i64)> = values
        .iter()
        .copied()
        .zip(weights.iter().copied())
        .collect();
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    pairs
}

/// The first value, in ascending order, at which the cumulative share of the
/// weight reaches `q`. `None` for no values or when none reaches it.
pub fn share_quantile(values: &[f64], weights: &[i64], q: f64) -> Option<f64> {
    let total: i64 = weights.iter().sum();
    let mut running: i64 = 0;
    for (value, weight) in by_value(values, weights) {
        running += weight;
        if running as f64 / total as f64 >= q {
            return Some(value);
        }
    }
    None
}

/// The first value, in ascending order, at which the running weight reaches
/// `q` × the total; the largest value when rounding lets none reach it.
/// `None` for no values.
pub fn running_quantile(values: &[f64], weights: &[i64], q: f64) -> Option<f64> {
    let pairs = by_value(values, weights);
    let total: i64 = weights.iter().sum();
    let mut running: i64 = 0;
    for (value, weight) in &pairs {
        running += weight;
        if running as f64 >= q * total as f64 {
            return Some(*value);
        }
    }
    pairs.last().map(|(value, _)| *value)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_even_count_takes_the_mean_of_the_two_middle_values() {
        assert_eq!(median(&[4.0, 1.0, 3.0, 2.0]), Some(2.5));
        assert_eq!(median(&[3.0, 1.0, 2.0]), Some(2.0));
        assert_eq!(median(&[]), None);
    }

    #[test]
    fn a_zero_mad_scales_nothing() {
        assert_eq!(location_scale(&[5.0, 5.0, 5.0, 9.0, 1.0]), None);
        assert_eq!(location_scale(&[0.25]), None);
        assert_eq!(robust_z(1.0, &[2.0, 2.0, 2.0]), None);
    }

    #[test]
    fn a_rank_between_two_values_takes_the_upper() {
        // 11 values, q = 0.05: rank 0.5.
        let values: Vec<f64> = (0..11).map(f64::from).collect();
        assert_eq!(quantile_nearest(&values, 0.05), Some(1.0));
        assert_eq!(quantile_nearest(&values, 0.95), Some(10.0));
        assert_eq!(quantile_nearest(&values, 0.5), Some(5.0));
    }

    #[test]
    fn a_weight_is_how_long_a_value_stood() {
        let (values, weights) = ([10.0, 20.0, 30.0], [1, 1, 8]);
        assert_eq!(weighted_mean(&values, &weights), 27.0);
        assert_eq!(share_quantile(&values, &weights, 0.5), Some(30.0));
        assert_eq!(running_quantile(&values, &weights, 0.1), Some(10.0));
    }
}
