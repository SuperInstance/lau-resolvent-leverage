//! Spectral Gap Stability: Davis-Kahan bound

use crate::Generator;
use nalgebra::DMatrix;
use serde::{Deserialize, Serialize};

pub struct SpectralGap;

fn operator_norm(m: &DMatrix<f64>) -> f64 {
    m.clone()
        .try_svd(false, false, f64::EPSILON, 100_000)
        .map_or(f64::NAN, |s| s.singular_values.max())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StabilityResult {
    pub perturbation_norm: f64,
    pub projection_perturbation: f64,
    pub spectral_gap: f64,
    pub davis_kahan_bound: f64,
    pub bound_satisfied: bool,
}

impl SpectralGap {
    /// The first-order estimate ‖δ‖/γ.
    pub fn davis_kahan_bound(perturbation_norm: f64, spectral_gap: f64) -> f64 {
        if spectral_gap <= 0.0 {
            return f64::INFINITY;
        }
        perturbation_norm / spectral_gap
    }

    /// For symmetric L and δ with ‖δ‖ < γ/2: how far the projector of the
    /// eigenvalues nearest zero moves, against ‖δ‖/(γ - ‖δ‖), in the operator
    /// norm. Otherwise the theorem does not apply and `bound_satisfied` is false.
    pub fn verify_stability(
        generator: &mut Generator,
        perturbation: &DMatrix<f64>,
    ) -> StabilityResult {
        let gap = generator.spectral_gap();
        let mut result = StabilityResult {
            perturbation_norm: f64::NAN,
            projection_perturbation: f64::NAN,
            spectral_gap: gap,
            davis_kahan_bound: f64::NAN,
            bound_satisfied: false,
        };
        let delta = Generator::new(perturbation.clone());
        if !generator.is_symmetric()
            || !delta.is_symmetric()
            || perturbation.shape() != generator.matrix.shape()
        {
            return result;
        }
        let kernel = generator.kernel().len();
        let norm = operator_norm(perturbation);
        result.perturbation_norm = norm;
        let e = crate::RieszProjection::compute(generator);
        let Some(eigen) =
            (&generator.matrix + perturbation).try_symmetric_eigen(f64::EPSILON, 100_000)
        else {
            return result;
        };
        let mut order: Vec<usize> = (0..generator.dim()).collect();
        order.sort_by(|&a, &b| {
            eigen.eigenvalues[a]
                .abs()
                .total_cmp(&eigen.eigenvalues[b].abs())
        });
        let mut moved = DMatrix::zeros(generator.dim(), generator.dim());
        for &i in order.iter().take(kernel) {
            let v = eigen.eigenvectors.column(i);
            moved += v * v.transpose();
        }
        result.projection_perturbation = operator_norm(&(moved - e));
        if norm < gap / 2.0 {
            result.davis_kahan_bound = norm / (gap - norm);
            result.bound_satisfied =
                result.projection_perturbation <= result.davis_kahan_bound + 1e-9;
        } else {
            result.davis_kahan_bound = f64::INFINITY;
        }
        result
    }

    /// Symmetric test perturbations of the given sizes.
    pub fn batch_verify(generator: &mut Generator, scales: &[f64]) -> Vec<StabilityResult> {
        let n = generator.dim();
        scales
            .iter()
            .map(|&scale| {
                let delta = DMatrix::from_fn(n, n, |i, j| {
                    let (a, b) = (i.min(j), i.max(j));
                    scale * (((a * 7 + b * 13 + 1) % 11) as f64 - 5.0) / 10.0
                });
                Self::verify_stability(generator, &delta)
            })
            .collect()
    }

    pub fn projection_condition(generator: &mut Generator) -> f64 {
        let gap = generator.spectral_gap();
        if gap <= 0.0 {
            return f64::INFINITY;
        }
        1.0 / gap
    }
}
