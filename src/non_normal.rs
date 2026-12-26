//! Non-normal caveat: pseudospectral leverage

use crate::Generator;

pub struct PseudospectralLeverage;

impl PseudospectralLeverage {
    /// False for an invalid matrix.
    pub fn is_normal(generator: &Generator, tol: f64) -> bool {
        if !generator.is_valid() {
            return false;
        }
        let lt = &generator.matrix.transpose();
        let ltl = lt * &generator.matrix;
        let llt = &generator.matrix * lt;
        (&ltl - &llt).norm() <= tol * generator.matrix.norm().powi(2)
    }

    /// ‖LᵀL - LLᵀ‖ / ‖L‖²; NaN for an invalid matrix.
    pub fn departure_from_normality(generator: &Generator) -> f64 {
        if !generator.is_valid() {
            return f64::NAN;
        }
        let norm = generator.matrix.norm();
        if norm == 0.0 {
            return 0.0;
        }
        let unit = &generator.matrix / norm;
        (unit.transpose() * &unit - &unit * unit.transpose()).norm()
    }

    /// ‖R(λ)‖; infinite at an eigenvalue, NaN for invalid input.
    pub fn resolvent_norm(generator: &Generator, lambda: f64) -> f64 {
        if !generator.is_valid() || !lambda.is_finite() {
            return f64::NAN;
        }
        crate::ResolventSensitivity::resolvent_norm(generator, lambda).unwrap_or(f64::INFINITY)
    }

    /// ‖R(λ)‖ times dist(λ, σ(L)): 1 for normal matrices.
    pub fn leverage_factor(generator: &mut Generator, lambda: f64) -> f64 {
        let r_norm = Self::resolvent_norm(generator, lambda);
        r_norm * crate::ResolventSensitivity::spectral_distance(generator, lambda)
    }
}
