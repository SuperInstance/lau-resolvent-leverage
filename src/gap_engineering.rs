//! Gap Engineering

use crate::Generator;
use nalgebra::DMatrix;
use serde::{Deserialize, Serialize};

pub struct GapEngineering;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GapEngineeringResult {
    pub original_gap: f64,
    pub new_gap: f64,
    pub gap_ratio: f64,
}

impl GapEngineering {
    pub fn widen_gap(generator: &mut Generator, factor: f64) -> GapEngineeringResult {
        let original_gap = generator.spectral_gap();
        let n = generator.dim();
        let e = crate::RieszProjection::compute(generator);
        let i_minus_e = &DMatrix::identity(n, n) - &e;
        let l_periphery = &i_minus_e * &generator.matrix;
        let new_matrix = &generator.matrix + (factor - 1.0) * &l_periphery;
        let mut new_gen = Generator::new(new_matrix);
        let new_gap = new_gen.spectral_gap();
        GapEngineeringResult {
            original_gap,
            new_gap,
            gap_ratio: new_gap / original_gap,
        }
    }

    /// Divide the gap by `factor`, which must be at least 1 (else NaN).
    pub fn narrow_gap(generator: &mut Generator, factor: f64) -> GapEngineeringResult {
        let effective = if factor >= 1.0 {
            1.0 / factor
        } else {
            f64::NAN
        };
        Self::widen_gap(generator, effective)
    }

    pub fn tradeoff_curve(generator: &mut Generator, n_points: usize) -> Vec<(f64, f64)> {
        if n_points > crate::MAX_POINTS {
            return vec![];
        }
        (1..=n_points)
            .map(|i| {
                let factor = 0.5 + 2.0 * (i as f64) / (n_points as f64);
                let result = Self::widen_gap(generator, factor);
                (result.new_gap, 1.0 / result.new_gap)
            })
            .collect()
    }

    pub fn verify_stability_tradeoff(generator: &mut Generator) -> bool {
        let r1 = Self::widen_gap(generator, 2.0);
        let r2 = Self::widen_gap(generator, 0.5);
        r1.new_gap > r2.new_gap
    }
}
