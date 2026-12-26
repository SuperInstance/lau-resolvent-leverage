//! Application: analyze any lau-* crate

use crate::non_normal::PseudospectralLeverage;
use crate::slow_mode::SlowModeSteering;
use crate::Generator;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrateAnalysis {
    pub generator_dim: usize,
    pub spectral_gap: f64,
    pub kernel_dim: usize,
    pub is_normal: bool,
    pub departure_from_normality: f64,
    pub stability_margin: f64,
    pub steerability: f64,
    pub coupling_strength: f64,
    pub slow_mode_count: usize,
    pub riesz_idempotent_error: f64,
}

impl CrateAnalysis {
    pub fn analyze(generator: &mut Generator) -> Self {
        let decomp = generator.decompose();
        let gap = decomp.spectral_gap;
        let kernel_dim = decomp.kernel_dim;
        let dim = generator.dim();

        let e = crate::RieszProjection::compute(generator);
        let e2 = &e * &e;
        let riesz_error = (&e2 - &e).norm();

        let is_normal = PseudospectralLeverage::is_normal(generator, 1e-6);
        let departure = PseudospectralLeverage::departure_from_normality(generator);
        let stability_margin = gap;
        let steerability = if gap > 1e-15 {
            1.0 / gap
        } else {
            f64::INFINITY
        };
        let coupling = crate::MutualConstitution::coupling_strength(generator);

        let slow_modes = SlowModeSteering::slow_modes(generator, dim);
        let slow_count = slow_modes.iter().filter(|(g, _)| *g < 2.0 * gap).count();

        CrateAnalysis {
            generator_dim: dim,
            spectral_gap: gap,
            kernel_dim,
            is_normal,
            departure_from_normality: departure,
            stability_margin,
            steerability,
            coupling_strength: coupling,
            slow_mode_count: slow_count,
            riesz_idempotent_error: riesz_error,
        }
    }

    pub fn analyze_graph(adjacency: &nalgebra::DMatrix<f64>) -> Self {
        let mut gen = Generator::from_graph_laplacian(adjacency);
        Self::analyze(&mut gen)
    }

    pub fn summary(&self) -> String {
        format!(
            "Resolvent Leverage Analysis\n\
             ===========================\n\
             Dimension: {}\n\
             Kernel dimension: {}\n\
             Spectral gap γ: {:.6}\n\
             Normal: {}\n\
             Departure from normality: {:.6e}\n\
             Stability margin: {:.6}\n\
             Steerability (1/γ): {:.6}\n\
             Coupling strength: {:.6}\n\
             Slow mode count: {}\n\
             Riesz idempotent error: {:.2e}\n",
            self.generator_dim,
            self.kernel_dim,
            self.spectral_gap,
            self.is_normal,
            self.departure_from_normality,
            self.stability_margin,
            self.steerability,
            self.coupling_strength,
            self.slow_mode_count,
            self.riesz_idempotent_error,
        )
    }
}
