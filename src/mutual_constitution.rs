//! Mutual Constitution

use crate::Generator;
use nalgebra::DMatrix;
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
            constitution_holds: idempotent_error < 1e-6 * e.norm().max(1e-10),
        }
    }

    pub fn verify_periphery_to_center_flow(generator: &mut Generator) -> bool {
        let n = generator.dim();
        let gap = generator.spectral_gap();
        let kernel = generator.kernel();
        let mut peripheral = nalgebra::DVector::from_fn(n, |i, _| (i + 1) as f64);
        for kv in &kernel {
            let kv = nalgebra::DVector::from_vec(kv.iter().cloned().collect());
            let proj = peripheral.dot(&kv) / kv.dot(&kv);
            peripheral -= proj * kv;
        }
        if peripheral.norm() < 1e-10 {
            return true;
        }
        let sg = crate::CollapseRate::semigroup(generator, 1.0 / gap.max(1e-10));
        let evolved = &sg * &peripheral;
        evolved.norm() < peripheral.norm()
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
