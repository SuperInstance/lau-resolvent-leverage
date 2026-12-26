//! Slow-mode steering

use crate::Generator;
use nalgebra::DVector;
use serde::{Deserialize, Serialize};

pub struct SlowModeSteering;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SteeringResult {
    pub gap: f64,
    pub leverage: f64,
    pub rank: usize,
}

impl SlowModeSteering {
    /// Non-zero eigenvalues of smallest size with their eigenvectors. Empty for
    /// a matrix that is not symmetric (not supported).
    pub fn slow_modes(generator: &mut Generator, n_modes: usize) -> Vec<(f64, DVector<f64>)> {
        if !generator.is_symmetric() {
            return vec![];
        }
        let Some(eigen) = generator
            .matrix
            .clone()
            .try_symmetric_eigen(f64::EPSILON, 100_000)
        else {
            return vec![];
        };
        let mut indexed: Vec<(usize, f64)> = eigen
            .eigenvalues
            .iter()
            .enumerate()
            .map(|(i, &ev)| (i, ev.abs()))
            .collect();
        indexed.sort_by(|a, b| a.1.total_cmp(&b.1));

        indexed
            .iter()
            .skip(generator.kernel().len())
            .take(n_modes)
            .map(|&(idx, gap)| (gap, eigen.eigenvectors.column(idx).into_owned()))
            .collect()
    }

    pub fn steering_leverage(generator: &mut Generator) -> Vec<SteeringResult> {
        let modes = Self::slow_modes(generator, generator.dim());
        modes
            .iter()
            .enumerate()
            .map(|(rank, (gap, _))| {
                let leverage = if *gap > 1e-15 {
                    1.0 / gap
                } else {
                    f64::INFINITY
                };
                SteeringResult {
                    gap: *gap,
                    leverage,
                    rank,
                }
            })
            .collect()
    }

    pub fn minimum_evidence(generator: &mut Generator, target_shift: f64) -> f64 {
        let gap = generator.spectral_gap();
        gap * target_shift
    }
}
