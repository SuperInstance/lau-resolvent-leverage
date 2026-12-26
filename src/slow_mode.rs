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
    pub fn slow_modes(generator: &mut Generator, n_modes: usize) -> Vec<(f64, DVector<f64>)> {
        let eigen = generator.matrix.clone().symmetric_eigen();
        let n = generator.dim();
        let mut indexed: Vec<(usize, f64)> = eigen
            .eigenvalues
            .iter()
            .enumerate()
            .filter(|(_, &ev)| ev.abs() >= 1e-8)
            .map(|(i, &ev)| (i, ev.abs()))
            .collect();
        indexed.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());

        indexed
            .iter()
            .take(n_modes)
            .map(|&(idx, gap)| {
                let v = eigen.eigenvectors.column(idx);
                (gap, DVector::from_fn(n, |i, _| v[i]))
            })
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
