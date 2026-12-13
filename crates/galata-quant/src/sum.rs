//! **Sums in numpy's order.** numpy adds a contiguous float64 array pairwise:
//! blocks of up to 128 values through eight running sums, and longer arrays
//! split in two at a multiple of eight. The fitted models are held to numpy's
//! arithmetic at 1e-12 (`port-fitted-covariance-to-rust`, design D2), and a
//! likelihood is a sum of thousands of terms, so its sums are added in the
//! same order rather than left to drift by a few ulps.

const BLOCK: usize = 128;

/// `np.sum` of a contiguous float64 array.
pub fn pairwise(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut res = 0.0;
        for &v in a {
            res += v;
        }
        res
    } else if n <= BLOCK {
        let mut r = [0.0f64; 8];
        r.copy_from_slice(&a[..8]);
        let mut i = 8;
        while i < n - (n % 8) {
            for (j, rj) in r.iter_mut().enumerate() {
                *rj += a[i + j];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += a[i];
            i += 1;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        pairwise(&a[..n2]) + pairwise(&a[n2..])
    }
}

/// `np.mean`: the pairwise sum over the count.
pub fn mean(a: &[f64]) -> f64 {
    pairwise(a) / a.len() as f64
}

/// numpy's linear interpolation between two order statistics (`_lerp`), so a
/// quantile reads as `np.quantile` gives it.
fn lerp(a: f64, b: f64, t: f64) -> f64 {
    let diff = b - a;
    if t >= 0.5 {
        b - diff * (1.0 - t)
    } else {
        a + diff * t
    }
}

/// `np.quantile(a, q)` with its default, linear method. `a` need not be
/// sorted; an empty `a` gives NaN.
pub fn quantile(a: &[f64], q: f64) -> f64 {
    if a.is_empty() {
        return f64::NAN;
    }
    let mut s = a.to_vec();
    s.sort_by(|x, y| x.total_cmp(y));
    let index = q * (s.len() - 1) as f64;
    let lo = index.floor() as usize;
    let hi = (lo + 1).min(s.len() - 1);
    lerp(s[lo], s[hi], index - lo as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_arrays_add_in_order() {
        assert_eq!(pairwise(&[1.0, 2.0, 3.0]), 6.0);
        assert_eq!(pairwise(&[]), 0.0);
    }

    #[test]
    fn a_block_is_added_through_eight_sums() {
        // 1e16 + 1 + ... loses the ones in sequence but not in eight lanes.
        let mut a = vec![1.0; 16];
        a[0] = 1e16;
        a[8] = -1e16;
        // lane 0 holds 1e16 - 1e16 = 0; the other lanes hold 2 each.
        assert_eq!(pairwise(&a), 14.0);
    }

    #[test]
    fn a_long_array_splits_at_a_multiple_of_eight() {
        let a: Vec<f64> = (0..1000).map(|i| i as f64 * 0.1).collect();
        let n2 = 1000 / 2 - (1000 / 2) % 8;
        assert_eq!(pairwise(&a), pairwise(&a[..n2]) + pairwise(&a[n2..]));
    }

    #[test]
    fn quantiles_interpolate_as_numpy_does() {
        let a = [4.0, 1.0, 3.0, 2.0];
        assert_eq!(quantile(&a, 0.0), 1.0);
        assert_eq!(quantile(&a, 1.0), 4.0);
        assert_eq!(quantile(&a, 0.5), 2.5);
        assert!((quantile(&a, 0.1) - 1.3).abs() < 1e-15);
    }
}
