//! Riesz Projection: e = (1/2πi)∮ R(λ)dλ

use crate::Generator;
use nalgebra::DMatrix;

pub struct RieszProjection;

impl RieszProjection {
    /// The projector onto ker(L) that a contour integral of the resolvent around
    /// zero would give, computed from the null spaces of L and Lᵀ.
    pub fn compute(generator: &mut Generator) -> DMatrix<f64> {
        generator.image_e()
    }

    /// Verify idempotent: e² = e
    pub fn verify_idempotent(e: &DMatrix<f64>, tol: f64) -> bool {
        if !e.is_square() {
            return false;
        }
        let e2 = e * e;
        let diff = (&e2 - e).norm();
        diff < tol * e.norm().max(1e-10)
    }

    /// e fixes every kernel vector and L e = 0. False if the kernel is empty.
    pub fn verify_image_is_kernel(generator: &mut Generator, e: &DMatrix<f64>, tol: f64) -> bool {
        let kernel = generator.kernel();
        !kernel.is_empty()
            && e.shape() == generator.matrix.shape()
            && kernel.iter().all(|v| (e * v - v).norm() < tol)
            && Self::verify_kernel_property(generator, e, tol)
    }

    /// Verify Le = 0
    pub fn verify_kernel_property(generator: &Generator, e: &DMatrix<f64>, tol: f64) -> bool {
        if !generator.is_valid() || e.shape() != generator.matrix.shape() {
            return false;
        }
        let product = &generator.matrix * e;
        product.norm() < tol * generator.matrix.norm().max(1e-10)
    }
}
