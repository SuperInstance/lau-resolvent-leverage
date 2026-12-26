//! Non-normal caveat: pseudospectral leverage

use crate::Generator;
use serde::{Deserialize, Serialize};

pub struct PseudospectralLeverage;

impl PseudospectralLeverage {
    pub fn is_normal(generator: &Generator, tol: f64) -> bool {
        let lt = &generator.matrix.transpose();
        let ltl = lt * &generator.matrix;
        let llt = &generator.matrix * lt;
        (&ltl - &llt).norm() < tol * generator.matrix.norm().max(1e-10)
    }

    pub fn departure_from_normality(generator: &Generator) -> f64 {
        let lt = &generator.matrix.transpose();
        let ltl = lt * &generator.matrix;
        let llt = &generator.matrix * lt;
        let departure = (&ltl - &llt).norm();
        let norm_sq = generator.matrix.norm().powi(2);
        if norm_sq < 1e-30 {
            return 0.0;
        }
        departure / norm_sq
    }

    pub fn transient_amplification_bound(generator: &Generator) -> f64 {
        let departure = Self::departure_from_normality(generator);
        let n = generator.dim() as f64;
        departure.sqrt() * n
    }

    /// For non-normal L, compute resolvent norm for real lambda
    pub fn resolvent_norm(generator: &Generator, lambda: f64) -> f64 {
        let n = generator.dim();
        let mut a = generator.matrix.clone();
        for i in 0..n {
            a[(i, i)] -= lambda;
        }
        match a.try_inverse() {
            Some(inv) => inv.svd(false, false).singular_values[0],
            None => f64::INFINITY,
        }
    }

    pub fn leverage_factor(generator: &mut Generator, lambda: f64) -> f64 {
        let r_norm = Self::resolvent_norm(generator, lambda);
        let eigenvalues = &generator.decompose().eigenvalues_real;
        let dist = eigenvalues
            .iter()
            .map(|&ev| (ev - lambda).abs())
            .fold(f64::INFINITY, |a, b| a.min(b));
        let expected = 1.0 / dist.max(1e-15);
        r_norm / expected
    }
}
