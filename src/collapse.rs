//! Collapse Rate: e^{-tL} → e at rate γ

use crate::Generator;
use nalgebra::DMatrix;
use serde::{Deserialize, Serialize};

pub struct CollapseRate;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CollapseResult {
    pub times: Vec<f64>,
    pub distances: Vec<f64>,
    pub observed_rate: f64,
    pub expected_rate: f64,
    pub rate_match: bool,
}

impl CollapseRate {
    /// The matrix exponential e^(-tL), by scaling and squaring. All NaN for an
    /// invalid matrix or time, or when t‖L‖ is above 1e12.
    pub fn semigroup(generator: &Generator, t: f64) -> DMatrix<f64> {
        let (n, m) = generator.matrix.shape();
        let size = generator.matrix.norm() * t.abs();
        if !generator.is_valid() || !matches!(size, s if s <= 1e12) {
            return DMatrix::from_element(n, m, f64::NAN);
        }
        (&generator.matrix * (-t)).exp()
    }

    pub fn collapse_distance(generator: &mut Generator, t: f64) -> f64 {
        let e = crate::RieszProjection::compute(generator);
        let sg = Self::semigroup(generator, t);
        (&sg - &e).norm()
    }

    /// Distances ‖e^(-tL) - e‖ up to t = 10/rate, and the rate read from their
    /// second half. `rate_match` needs the two to agree within 25 per cent.
    /// Empty, with NaN rates, unless the decay rate is positive and finite.
    pub fn simulate_collapse(generator: &mut Generator, n_steps: usize) -> CollapseResult {
        let rate = generator.decay_rate();
        let steps = if rate.is_finite() && rate > 0.0 && n_steps <= crate::MAX_POINTS {
            n_steps
        } else {
            0
        };
        let e = crate::RieszProjection::compute(generator);
        let times: Vec<f64> = (0..steps)
            .map(|i| (i + 1) as f64 * (10.0 / rate) / (steps as f64))
            .collect();
        let distances: Vec<f64> = times
            .iter()
            .map(|&t| (&Self::semigroup(generator, t) - &e).norm())
            .collect();

        let (mid, last) = (steps / 2, steps.saturating_sub(1));
        let observed_rate = if mid < last && distances[last] > 0.0 {
            (distances[mid] / distances[last]).ln() / (times[last] - times[mid])
        } else {
            f64::NAN
        };

        CollapseResult {
            times,
            distances,
            observed_rate,
            expected_rate: rate,
            rate_match: matches!((observed_rate - rate).abs() / rate, r if r < 0.25),
        }
    }

    /// Whether e^(-tL) applied to (1, 2, ..., n) is in the kernel at `t_max`.
    pub fn verify_convergence_to_kernel(generator: &mut Generator, t_max: f64, tol: f64) -> bool {
        if !generator.is_valid() {
            return false;
        }
        let n = generator.dim();
        let test_vec = nalgebra::DVector::from_fn(n, |i, _| (i + 1) as f64);
        let sg = Self::semigroup(generator, t_max);
        let evolved = &sg * &test_vec;
        let lf = &generator.matrix * &evolved;
        lf.norm() < tol * generator.matrix.norm().max(1e-10)
    }
}
