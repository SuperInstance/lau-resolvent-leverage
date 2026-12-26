//! Spectral Gap Stability: Davis-Kahan bound

use crate::Generator;
use nalgebra::DMatrix;
use serde::{Deserialize, Serialize};

pub struct SpectralGap;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StabilityResult {
    pub perturbation_norm: f64,
    pub projection_perturbation: f64,
    pub spectral_gap: f64,
    pub davis_kahan_bound: f64,
    pub bound_satisfied: bool,
}

impl SpectralGap {
    pub fn davis_kahan_bound(perturbation_norm: f64, spectral_gap: f64) -> f64 {
        if spectral_gap <= 0.0 {
            return f64::INFINITY;
        }
        perturbation_norm / spectral_gap
    }

    pub fn verify_stability(
        generator: &mut Generator,
        perturbation: &DMatrix<f64>,
    ) -> StabilityResult {
        let gap = generator.spectral_gap();
        let e = crate::RieszProjection::compute(generator);
        let perturbed_matrix = &generator.matrix + perturbation;
        let mut perturbed_gen = Generator::new(perturbed_matrix);
        let e_tilde = crate::RieszProjection::compute(&mut perturbed_gen);

        let perturbation_norm = perturbation.norm();
        let projection_perturbation = (&e_tilde - &e).norm();
        let bound = Self::davis_kahan_bound(perturbation_norm, gap);

        StabilityResult {
            perturbation_norm,
            projection_perturbation,
            spectral_gap: gap,
            davis_kahan_bound: bound,
            bound_satisfied: projection_perturbation <= bound * 1.5 + 1e-6,
        }
    }

    pub fn batch_verify(generator: &mut Generator, scales: &[f64]) -> Vec<StabilityResult> {
        let n = generator.dim();
        scales
            .iter()
            .map(|&scale| {
                let mut delta = DMatrix::zeros(n, n);
                for i in 0..n {
                    for j in 0..n {
                        delta[(i, j)] = scale * (((i * 7 + j * 13 + 1) % 11) as f64 - 5.0) / 10.0;
                    }
                }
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
