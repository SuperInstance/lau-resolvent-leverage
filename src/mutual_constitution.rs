//! Mutual Constitution

use crate::Generator;
use serde::{Deserialize, Serialize};

pub struct MutualConstitution;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConstitutionResult {
    pub reconstruction_error: f64,
    pub flow_rate: f64,
    pub constitution_holds: bool,
}

impl MutualConstitution {
    pub fn center_from_periphery(generator: &mut Generator) -> ConstitutionResult {
        let e = crate::RieszProjection::compute(generator);
        let e2 = &e * &e;
        let idempotent_error = (&e2 - &e).norm();
        let gap = generator.spectral_gap();
        ConstitutionResult {
            reconstruction_error: idempotent_error,
            flow_rate: gap,
            constitution_holds: !generator.kernel().is_empty()
                && idempotent_error < 1e-6 * e.norm().max(1e-10),
        }
    }

    /// Whether the part of (1, 2, ..., n) outside the kernel has shrunk at
    /// t = 10/rate. False if the decay rate is not positive or not known.
    pub fn verify_periphery_to_center_flow(generator: &mut Generator) -> bool {
        let rate = generator.decay_rate();
        if !matches!(rate, r if r > 0.0) {
            return false;
        }
        let n = generator.dim();
        let e = crate::RieszProjection::compute(generator);
        let start = nalgebra::DVector::from_fn(n, |i, _| (i + 1) as f64);
        let peripheral = &start - &e * &start;
        if peripheral.norm() < 1e-10 {
            return true;
        }
        let sg = crate::CollapseRate::semigroup(generator, 10.0 / rate);
        (&sg * &peripheral).norm() < peripheral.norm()
    }

    pub fn coupling_strength(generator: &mut Generator) -> f64 {
        let gap = generator.spectral_gap();
        if gap <= 0.0 {
            return f64::INFINITY;
        }
        1.0 / gap
    }

    pub fn verify(generator: &mut Generator) -> bool {
        let result = Self::center_from_periphery(generator);
        let flow = Self::verify_periphery_to_center_flow(generator);
        result.constitution_holds && flow
    }
}
