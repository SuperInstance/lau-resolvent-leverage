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
    /// Matrix exponential via Taylor series
    pub fn semigroup(generator: &Generator, t: f64) -> DMatrix<f64> {
        let n = generator.dim();
        let neg_t_l = &generator.matrix * (-t);
        let mut result = DMatrix::identity(n, n);
        let mut term = DMatrix::identity(n, n);
        for k in 1..40 {
            term = &term * &neg_t_l / (k as f64);
            result += &term;
            if term.norm() < 1e-14 {
                break;
            }
        }
        result
    }

    pub fn collapse_distance(generator: &mut Generator, t: f64) -> f64 {
        let e = crate::RieszProjection::compute(generator);
        let sg = Self::semigroup(generator, t);
        (&sg - &e).norm()
    }

    pub fn simulate_collapse(generator: &mut Generator, n_steps: usize) -> CollapseResult {
        let gap = generator.spectral_gap();
        let e = crate::RieszProjection::compute(generator);
        let max_t = 5.0 / gap.max(1e-10);
        let times: Vec<f64> = (0..n_steps)
            .map(|i| (i + 1) as f64 * max_t / (n_steps as f64))
            .collect();
        let distances: Vec<f64> = times
            .iter()
            .map(|&t| (&Self::semigroup(generator, t) - &e).norm())
            .collect();

        let observed_rate = if distances.len() >= 2 && distances[0] > 1e-10 {
            let log_ratio =
                distances.last().unwrap().max(1e-30).ln() - distances[0].max(1e-30).ln();
            let dt = times.last().unwrap() - times[0];
            -log_ratio / dt
        } else {
            0.0
        };

        CollapseResult {
            times,
            distances,
            observed_rate,
            expected_rate: gap,
            rate_match: (observed_rate - gap).abs() / gap.max(1e-10) < 2.0,
        }
    }

    pub fn verify_convergence_to_kernel(generator: &mut Generator, t_max: f64, tol: f64) -> bool {
        let n = generator.dim();
        let test_vec = nalgebra::DVector::from_fn(n, |i, _| (i + 1) as f64);
        let sg = Self::semigroup(generator, t_max);
        let evolved = &sg * &test_vec;
        let lf = &generator.matrix * &evolved;
        lf.norm() < tol * generator.matrix.norm().max(1e-10)
    }
}
