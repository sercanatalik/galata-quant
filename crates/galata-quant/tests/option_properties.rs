//! Properties of `option::black76` over many valid inputs
//! (`add-option-pricing`, task 2.3): each analytic greek against a central
//! difference of the undiscounted price, and delta continuous across the
//! strike as expiry shrinks.
//!
//! The inputs come from a fixed-seed generator, so a failure is reproduced by
//! running the test again; it names the inputs.

use galata_quant::option::{DAYS_PER_YEAR, Right, VOL_POINT, black76};

/// SplitMix64: a fixed, dependency-free stream of uniforms in [0, 1).
struct Uniform(u64);

impl Uniform {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 53) as f64
    }

    fn between(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next()
    }
}

/// The undiscounted price, which the greeks are of.
fn b(right: Right, f: f64, k: f64, t: f64, s: f64) -> f64 {
    black76(right, f, k, t, s, 1.0).unwrap().value
}

/// A central difference with a step relative to x: the first and second
/// derivatives, each with the rounding error the difference itself carries.
/// Subtracting prices of size |g| loses about ε·|g|, which the step divides
/// by h (first) or h² (second); a greek far smaller than that noise cannot be
/// checked by a difference, only bounded by it.
struct Diff {
    first: f64,
    second: f64,
    noise_first: f64,
    noise_second: f64,
}

fn diff(g: impl Fn(f64) -> f64, x: f64, rel: f64) -> Diff {
    let h = x * rel;
    let up = g(x + h);
    let mid = g(x);
    let down = g(x - h);
    // A few ulps of the largest price, and of the argument's own scale.
    let size = 8.0 * f64::EPSILON * (up.abs().max(mid.abs()).max(down.abs()) + x);
    Diff {
        first: (up - down) / (2.0 * h),
        second: (up - 2.0 * mid + down) / (h * h),
        noise_first: size / h,
        noise_second: 4.0 * size / (h * h),
    }
}

/// The analytic greek within 1e-6 relative of the difference, beyond the
/// difference's own rounding.
fn agree(what: &str, analytic: f64, numeric: f64, noise: f64, inputs: &str) {
    let tol = 1e-6 * analytic.abs() + noise;
    assert!(
        (analytic - numeric).abs() <= tol,
        "{what}: analytic {analytic:e}, central difference {numeric:e} (noise {noise:e}), at {inputs}"
    );
}

#[test]
fn each_greek_agrees_with_a_central_difference() {
    let mut u = Uniform(20261129);
    for _ in 0..2000 {
        let right = if u.next() < 0.5 {
            Right::Call
        } else {
            Right::Put
        };
        let f = u.between(100.0, 100_000.0);
        let k = f * u.between(0.7, 1.4);
        // One day to two years, and volatility of 10% to 150%: where the
        // book's options live and finite differences are well conditioned.
        let t = u.between(1.0 / 365.0, 2.0);
        let s = u.between(0.1, 1.5);
        let inputs = format!("{right:?} F={f} K={k} T={t} σ={s}");
        let p = black76(right, f, k, t, s, 0.97).unwrap();

        // The step in the forward scales with σ√T, the width of its distribution.
        let df = diff(|x| b(right, x, k, t, s), f, 1e-4 * s * t.sqrt());
        agree("delta", p.delta, df.first, df.noise_first, &inputs);
        agree("gamma", p.gamma, df.second, df.noise_second, &inputs);
        let dv = diff(|x| b(right, f, k, t, x), s, 1e-5);
        let to_point = VOL_POINT;
        agree(
            "vega",
            p.vega,
            dv.first * to_point,
            dv.noise_first * to_point,
            &inputs,
        );
        let dt = diff(|x| b(right, f, k, x, s), t, 1e-5);
        let to_day = -1.0 / DAYS_PER_YEAR;
        agree(
            "theta",
            p.theta,
            dt.first * to_day,
            dt.noise_first / DAYS_PER_YEAR,
            &inputs,
        );
    }
}

#[test]
fn delta_is_continuous_across_the_strike_as_expiry_shrinks() {
    // At one hour, a 1e-6 relative step across the strike moves delta by
    // far less than the jump of the expiry-day step function.
    let hour = 1.0 / (DAYS_PER_YEAR * 24.0);
    for right in [Right::Call, Right::Put] {
        let k = 60_000.0;
        let below = black76(right, k * (1.0 - 1e-6), k, hour, 0.6, 1.0)
            .unwrap()
            .delta;
        let at = black76(right, k, k, hour, 0.6, 1.0).unwrap().delta;
        let above = black76(right, k * (1.0 + 1e-6), k, hour, 0.6, 1.0)
            .unwrap()
            .delta;
        assert!(below < at && at < above, "{right:?}: {below} {at} {above}");
        assert!(
            above - below < 1e-3,
            "{right:?}: delta jumps {}",
            above - below
        );
        // At the money, an hour out, delta is near one half.
        assert!((at.abs() - 0.5).abs() < 0.01, "{right:?}: {at}");
    }
}
