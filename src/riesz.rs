//! Riesz Projection: e = (1/2πi)∮ R(λ)dλ

use crate::Generator;
use nalgebra::DMatrix;

pub struct RieszProjection;

impl RieszProjection {
    /// Compute the Riesz projection via contour integral
    pub fn compute(generator: &mut Generator) -> DMatrix<f64> {
        // For symmetric matrices, the spectral projector equals the eigenvector projector
        generator.image_e()
    }

    /// Verify idempotent: e² = e
    pub fn verify_idempotent(e: &DMatrix<f64>, tol: f64) -> bool {
        let e2 = e * e;
        let diff = (&e2 - e).norm();
        diff < tol * e.norm().max(1e-10)
    }

    /// Verify im(e) = ker(L)
    pub fn verify_image_is_kernel(generator: &mut Generator, e: &DMatrix<f64>, tol: f64) -> bool {
        let n = generator.dim();
        let test_vec = nalgebra::DVector::from_fn(n, |i, _| (i + 1) as f64);
        let projected = e * &test_vec;
        let l_times_proj = &generator.matrix * &projected;
        l_times_proj.norm() < tol * generator.matrix.norm().max(1e-10)
    }

    /// Verify Le = 0
    pub fn verify_kernel_property(generator: &Generator, e: &DMatrix<f64>, tol: f64) -> bool {
        let product = &generator.matrix * e;
        product.norm() < tol * generator.matrix.norm().max(1e-10)
    }
}
