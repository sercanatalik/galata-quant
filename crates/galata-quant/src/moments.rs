//! **Realized moments of one period's intraday returns** (Amaya,
//! Christoffersen, Jacobs and Vasquez 2015; `port-ten-signals-to-rust`).
//!
//! Over a period's N log returns: RV = Σr², skewness = √N·Σr³ / RV^{3/2},
//! kurtosis = N·Σr⁴ / RV². galata-research's
//! `gr.timeseries.realized_moments` is the oracle, on
//! `testdata/signals/moments.json`.
//!
//! **N is the returns passed in.** Both moments scale with N, so the caller
//! drops what is not a return (a bar after a hole, a closed market's hours)
//! before calling, and the count is what remains. A period under `min_n`
//! returns, or with no variance, has no skewness or kurtosis and keeps its
//! count and RV.

/// One period's count, realized variance and, where they are defined, its
/// realized skewness and kurtosis.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Moments {
    /// The returns in the period.
    pub n: usize,
    /// Σr².
    pub rv: f64,
    /// √N·Σr³ / RV^{3/2}; `None` under `min_n` returns or with no variance.
    pub skew: Option<f64>,
    /// N·Σr⁴ / RV²; `None` where the skewness is.
    pub kurt: Option<f64>,
}

/// The realized moments of `returns`.
pub fn realized(returns: &[f64], min_n: usize) -> Moments {
    let n = returns.len();
    let rv: f64 = returns.iter().map(|r| r * r).sum();
    let s3: f64 = returns.iter().map(|r| r.powi(3)).sum();
    let s4: f64 = returns.iter().map(|r| r.powi(4)).sum();
    let defined = n >= min_n && rv > 0.0;
    Moments {
        n,
        rv,
        skew: defined.then(|| (n as f64).sqrt() * s3 / rv.powf(1.5)),
        kurt: defined.then(|| n as f64 * s4 / (rv * rv)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_equal_and_opposite_returns() {
        let m = realized(&[0.01, -0.01], 2);
        assert_eq!(m.n, 2);
        assert!((m.rv - 2e-4).abs() < 1e-18);
        assert!(m.skew.unwrap().abs() < 1e-9);
        assert!((m.kurt.unwrap() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn too_few_returns_keep_their_count() {
        let m = realized(&[0.01; 49], 50);
        assert_eq!((m.n, m.skew, m.kurt), (49, None, None));
        assert!(m.rv > 0.0);
    }

    #[test]
    fn no_variance_has_no_moments() {
        let m = realized(&[0.0; 60], 50);
        assert_eq!((m.rv, m.skew, m.kurt), (0.0, None, None));
    }
}
