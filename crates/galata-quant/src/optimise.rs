//! **Bounded minimisation**: limited-memory BFGS projected onto a box
//! (`port-fitted-covariance-to-rust`, design D1).
//!
//! The fitted models' constraints are bounds on each parameter and one
//! linear inequality (persistence below one). The models state the
//! inequality through a reparameterisation, so a box is all this needs to
//! keep: each step is projected onto it, and a coordinate held at a bound by
//! its gradient is left out of the quasi-Newton direction until the gradient
//! turns.
//!
//! Gradients are central differences, one-sided against a bound. Nothing is
//! random: the same function and start give bit-identical results.
//!
//! It is not scipy's L-BFGS-B, and it is not meant to land where arch's
//! SLSQP lands to the last digit. What it promises is a minimum at least as
//! low as theirs; the fixtures check that, they do not hold it (design D2).

/// How hard to look, and when to stop.
#[derive(Debug, Clone, Copy)]
pub struct Options {
    /// Iterations before giving up.
    pub max_iterations: usize,
    /// Pairs of (step, gradient change) the direction remembers.
    pub memory: usize,
    /// Stop when an iteration lowers f by less than this, relative to |f|.
    pub ftol: f64,
    /// Stop when no free coordinate's gradient exceeds this.
    pub gtol: f64,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            max_iterations: 2000,
            memory: 10,
            ftol: 1e-15,
            gtol: 1e-10,
        }
    }
}

/// Where the search stopped.
#[derive(Debug, Clone)]
pub struct Minimum {
    /// The point, inside the box.
    pub x: Vec<f64>,
    /// f there.
    pub f: f64,
    /// Iterations taken.
    pub iterations: usize,
    /// Whether a stopping rule was met (the gradient or the change in f),
    /// rather than the iteration limit or a line search that found nothing.
    pub converged: bool,
}

fn project(x: &mut [f64], lower: &[f64], upper: &[f64]) {
    for i in 0..x.len() {
        x[i] = x[i].clamp(lower[i], upper[i]);
    }
}

/// The step for coordinate `i`'s difference: relative to its size, never
/// below 1e-8 in absolute terms.
fn step(x: f64) -> f64 {
    6.0554544523933395e-6 * x.abs().max(1e-3) // ε^(1/3)
}

/// Central differences of `f` at `x`, one-sided where a bound is nearer than
/// the step.
pub fn gradient<F: FnMut(&[f64]) -> f64>(
    f: &mut F,
    x: &[f64],
    fx: f64,
    lower: &[f64],
    upper: &[f64],
) -> Vec<f64> {
    let mut g = vec![0.0; x.len()];
    let mut probe = x.to_vec();
    for i in 0..x.len() {
        let h = step(x[i]);
        let up = x[i] + h <= upper[i];
        let down = x[i] - h >= lower[i];
        g[i] = if up && down {
            probe[i] = x[i] + h;
            let fp = f(&probe);
            probe[i] = x[i] - h;
            let fm = f(&probe);
            (fp - fm) / (2.0 * h)
        } else if up {
            probe[i] = x[i] + h;
            (f(&probe) - fx) / h
        } else if down {
            probe[i] = x[i] - h;
            (fx - f(&probe)) / h
        } else {
            0.0
        };
        probe[i] = x[i];
    }
    g
}

/// The coordinates the direction may move: not held at a bound by the
/// gradient pushing against it.
fn free(x: &[f64], g: &[f64], lower: &[f64], upper: &[f64]) -> Vec<bool> {
    (0..x.len())
        .map(|i| !((x[i] <= lower[i] && g[i] > 0.0) || (x[i] >= upper[i] && g[i] < 0.0)))
        .collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Minimise `f` from `x0` over the box `[lower, upper]` (infinite bounds
/// allowed). A non-finite f is a point the line search backs away from.
pub fn minimise<F: FnMut(&[f64]) -> f64>(
    mut f: F,
    x0: &[f64],
    lower: &[f64],
    upper: &[f64],
    options: Options,
) -> Minimum {
    let n = x0.len();
    let mut x = x0.to_vec();
    project(&mut x, lower, upper);
    let mut fx = f(&x);
    let mut g = gradient(&mut f, &x, fx, lower, upper);
    let mut history: Vec<(Vec<f64>, Vec<f64>, f64)> = Vec::new();
    let mut iterations = 0;
    let mut converged = false;
    while iterations < options.max_iterations {
        let mask = free(&x, &g, lower, upper);
        let gf: Vec<f64> = (0..n).map(|i| if mask[i] { g[i] } else { 0.0 }).collect();
        if gf.iter().all(|v| v.abs() <= options.gtol) {
            converged = true;
            break;
        }
        // Two-loop recursion on the free coordinates.
        let mut q = gf.clone();
        let mut alphas = Vec::with_capacity(history.len());
        for (s, y, rho) in history.iter().rev() {
            let a = rho * dot(s, &q);
            for i in 0..n {
                q[i] -= a * y[i];
            }
            alphas.push(a);
        }
        if let Some((s, y, _)) = history.last() {
            let yy = dot(y, y);
            if yy > 0.0 {
                let scale = dot(s, y) / yy;
                for v in q.iter_mut() {
                    *v *= scale;
                }
            }
        } else {
            // The first step: a unit move along the steepest descent at most.
            let norm = dot(&gf, &gf).sqrt();
            if norm > 1.0 {
                for v in q.iter_mut() {
                    *v /= norm;
                }
            }
        }
        for ((s, y, rho), a) in history.iter().zip(alphas.iter().rev()) {
            let b = rho * dot(y, &q);
            for i in 0..n {
                q[i] += s[i] * (a - b);
            }
        }
        let mut d: Vec<f64> = (0..n).map(|i| if mask[i] { -q[i] } else { 0.0 }).collect();
        if dot(&d, &gf) >= 0.0 {
            // Not a descent direction: forget the curvature and go down.
            history.clear();
            let norm = dot(&gf, &gf).sqrt().max(1.0);
            d = gf.iter().map(|v| -v / norm).collect();
        }
        // Backtracking along the projected path, Armijo's condition.
        let mut t = 1.0;
        let mut accepted = None;
        for _ in 0..60 {
            let mut trial: Vec<f64> = (0..n).map(|i| x[i] + t * d[i]).collect();
            project(&mut trial, lower, upper);
            let ft = f(&trial);
            let moved: Vec<f64> = (0..n).map(|i| trial[i] - x[i]).collect();
            if ft.is_finite() && ft <= fx + 1e-4 * dot(&g, &moved) {
                accepted = Some((trial, ft));
                break;
            }
            t *= 0.5;
        }
        iterations += 1;
        let Some((next, fnext)) = accepted else {
            if history.is_empty() {
                // Steepest descent found nothing lower: as close as the
                // differences can see.
                converged = true;
                break;
            }
            history.clear();
            continue;
        };
        let gnext = gradient(&mut f, &next, fnext, lower, upper);
        let s: Vec<f64> = (0..n).map(|i| next[i] - x[i]).collect();
        let y: Vec<f64> = (0..n).map(|i| gnext[i] - g[i]).collect();
        let sy = dot(&s, &y);
        if sy > 1e-12 * dot(&s, &s).sqrt() * dot(&y, &y).sqrt() && sy > 0.0 {
            history.push((s, y, 1.0 / sy));
            if history.len() > options.memory {
                history.remove(0);
            }
        }
        let drop = fx - fnext;
        x = next;
        g = gnext;
        let before = fx;
        fx = fnext;
        if drop <= options.ftol * before.abs().max(fx.abs()).max(1.0) {
            converged = true;
            break;
        }
    }
    Minimum {
        x,
        f: fx,
        iterations,
        converged,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rosenbrock(x: &[f64]) -> f64 {
        (1.0 - x[0]).powi(2) + 100.0 * (x[1] - x[0] * x[0]).powi(2)
    }

    #[test]
    fn finds_rosenbrocks_minimum() {
        let inf = f64::INFINITY;
        let m = minimise(
            rosenbrock,
            &[-1.2, 1.0],
            &[-inf, -inf],
            &[inf, inf],
            Options::default(),
        );
        assert!(m.converged);
        assert!(
            (m.x[0] - 1.0).abs() < 1e-5 && (m.x[1] - 1.0).abs() < 1e-5,
            "{:?}",
            m.x
        );
    }

    #[test]
    fn stops_at_a_bound_that_binds() {
        // The minimum (1, 1) lies outside x0 ≤ 0.5; on that bound it is (0.5, 0.25).
        let m = minimise(
            rosenbrock,
            &[-1.2, 1.0],
            &[-2.0, -2.0],
            &[0.5, 2.0],
            Options::default(),
        );
        assert_eq!(m.x[0], 0.5);
        assert!((m.x[1] - 0.25).abs() < 1e-5, "{:?}", m.x);
    }

    #[test]
    fn rosenbrock_inside_a_box() {
        let m = minimise(
            rosenbrock,
            &[0.0, 0.0],
            &[-1.5, -0.5],
            &[2.0, 3.0],
            Options::default(),
        );
        assert!(
            (m.x[0] - 1.0).abs() < 1e-5 && (m.x[1] - 1.0).abs() < 1e-5,
            "{:?}",
            m.x
        );
    }

    #[test]
    fn the_same_start_gives_the_same_bits() {
        let inf = f64::INFINITY;
        let a = minimise(
            rosenbrock,
            &[-1.2, 1.0],
            &[-inf, -inf],
            &[inf, inf],
            Options::default(),
        );
        let b = minimise(
            rosenbrock,
            &[-1.2, 1.0],
            &[-inf, -inf],
            &[inf, inf],
            Options::default(),
        );
        assert_eq!(a.x[0].to_bits(), b.x[0].to_bits());
        assert_eq!(a.x[1].to_bits(), b.x[1].to_bits());
        assert_eq!(a.f.to_bits(), b.f.to_bits());
    }
}
