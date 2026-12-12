//! **A bucket's realized measures from the returns inside it**
//! (`port-realvol-to-rust`).
//!
//! Over a bucket's fine log returns: RV = Σr², the semivariances RS⁺ and RS⁻
//! that split it by each return's sign (Barndorff-Nielsen, Kinnebrock and
//! Shephard 2010), and the realized quarticity RQ = (n/3)·Σr⁴
//! (Barndorff-Nielsen and Shephard 2002). galata-research's
//! `gr.timeseries.realized_from` is the oracle, on
//! `testdata/signals/realized.json`.
//!
//! **A bucket holds every return it should, or has no measure.** A sum over a
//! partial bucket understates, so a bucket with fewer returns than `expected`
//! keeps its count and nothing else. The caller passes the returns that exist:
//! a bar after a hole has no return and is not among them, which is how a
//! hole shows as a short count.

/// One bucket's count and, where the bucket is whole, its realized measures.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Realized {
    /// The returns in the bucket.
    pub n: usize,
    /// The returns a whole bucket holds.
    pub expected: usize,
    /// The measures; `None` unless `n == expected`.
    pub measures: Option<Measures>,
}

/// A whole bucket's realized measures.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Measures {
    /// Σr².
    pub rv: f64,
    /// Σr² over the positive returns.
    pub rs_plus: f64,
    /// Σr² over the negative returns.
    pub rs_minus: f64,
    /// (n/3)·Σr⁴.
    pub rq: f64,
}

/// The realized measures of a bucket whose returns are `returns`, of the
/// `expected` a whole bucket holds.
pub fn bucket(returns: &[f64], expected: usize) -> Realized {
    let n = returns.len();
    let measures = (n == expected).then(|| {
        let sq = |keep: fn(f64) -> bool| -> f64 {
            returns
                .iter()
                .filter(|r| keep(**r))
                .map(|r| r * r)
                .sum::<f64>()
        };
        Measures {
            rv: returns.iter().map(|r| r * r).sum(),
            rs_plus: sq(|r| r > 0.0),
            rs_minus: sq(|r| r < 0.0),
            rq: n as f64 / 3.0 * returns.iter().map(|r| r.powi(4)).sum::<f64>(),
        }
    });
    Realized {
        n,
        expected,
        measures,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_whole_bucket_has_its_measures() {
        let r = bucket(&[0.01, -0.02, 0.0, 0.03], 4);
        let m = r.measures.unwrap();
        assert!((m.rv - 0.0014).abs() < 1e-18);
        assert!((m.rs_plus - 0.0010).abs() < 1e-18);
        assert!((m.rs_minus - 0.0004).abs() < 1e-18);
        assert!((m.rv - m.rs_plus - m.rs_minus).abs() < 1e-18);
        let q = 4.0 / 3.0 * (0.01f64.powi(4) + 0.02f64.powi(4) + 0.03f64.powi(4));
        assert!((m.rq - q).abs() < 1e-18);
    }

    #[test]
    fn a_short_bucket_keeps_its_count_alone() {
        let r = bucket(&[0.01, -0.02, 0.03], 4);
        assert_eq!((r.n, r.expected), (3, 4));
        assert_eq!(r.measures, None);
    }

    #[test]
    fn a_bucket_with_too_many_returns_is_not_whole() {
        assert_eq!(bucket(&[0.01; 5], 4).measures, None);
    }

    #[test]
    fn equal_returns_split_to_one_side() {
        let m = bucket(&[0.01; 24], 24).measures.unwrap();
        assert_eq!(m.rs_minus, 0.0);
        assert_eq!(m.rs_plus, m.rv);
    }
}
