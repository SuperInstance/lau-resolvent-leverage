//! Resolvent Sensitivity: ‖R(λ)‖ = 1/dist(λ, σ(L))

use crate::Generator;
use nalgebra::DMatrix;

pub struct ResolventSensitivity;

impl ResolventSensitivity {
    /// The resolvent (λI - L)⁻¹. `None` for an invalid matrix or when λ is an
    /// eigenvalue to machine precision.
    pub fn resolvent_real(generator: &Generator, lambda: f64) -> Option<DMatrix<f64>> {
        if !generator.is_valid() || !lambda.is_finite() {
            return None;
        }
        let n = generator.dim();
        let a = DMatrix::identity(n, n) * lambda - &generator.matrix;
        let singular = a.clone().try_svd(false, false, f64::EPSILON, 100_000)?;
        let s = singular.singular_values;
        if s.min() <= 1e-13 * s.max() {
            return None;
        }
        a.try_inverse()
    }

    /// Compute ‖R(λ)‖ as largest singular value
    pub fn resolvent_norm(generator: &Generator, lambda: f64) -> Option<f64> {
        let r = Self::resolvent_real(generator, lambda)?;
        let svd = r.try_svd(false, false, f64::EPSILON, 100_000)?;
        Some(svd.singular_values.max())
    }

    /// Distance from λ to the nearest (possibly complex) eigenvalue; NaN if the
    /// spectrum is not known.
    pub fn spectral_distance(generator: &mut Generator, lambda: f64) -> f64 {
        let d = generator.decompose();
        d.eigenvalues_real
            .iter()
            .zip(&d.eigenvalues_imag)
            .map(|(&re, &im)| (re - lambda).hypot(im))
            .reduce(f64::min)
            .unwrap_or(f64::NAN)
    }

    /// Whether ‖R(λ)‖ = 1/dist(λ, σ(L)) to relative tolerance `tol`. This holds
    /// for normal matrices; others can have a larger norm.
    pub fn verify_identity(generator: &mut Generator, lambda: f64, tol: f64) -> Option<bool> {
        let r_norm = Self::resolvent_norm(generator, lambda)?;
        let expected = 1.0 / Self::spectral_distance(generator, lambda);
        if !expected.is_finite() {
            return None;
        }
        Some((r_norm - expected).abs() / expected < tol)
    }

    /// Sensitivity curve
    pub fn sensitivity_curve(generator: &mut Generator, n_points: usize) -> Vec<(f64, f64)> {
        let gap = generator.spectral_gap();
        let mut result = Vec::new();
        if !gap.is_finite() || n_points > crate::MAX_POINTS {
            return result;
        }
        for i in 1..=n_points {
            let lambda = gap * (i as f64) / (n_points as f64);
            if let Some(norm) = Self::resolvent_norm(generator, lambda) {
                result.push((lambda, norm));
            }
        }
        result
    }

    /// Verify ‖R(λ)‖ → ∞ as λ → 0
    pub fn verify_infinite_sensitivity(generator: &mut Generator) -> bool {
        let gap = generator.spectral_gap();
        if !gap.is_finite() || gap <= 0.0 || generator.kernel().is_empty() {
            return false;
        }
        let vals: Vec<f64> = [0.5, 0.2, 0.1, 0.05, 0.01]
            .iter()
            .map(|f| f * gap)
            .filter_map(|lambda| Self::resolvent_norm(generator, lambda))
            .collect();
        if vals.len() < 2 {
            return false;
        }
        vals.windows(2).all(|w| w[1] > w[0])
    }

    /// Verify on a graph Laplacian
    pub fn verify_on_graph_laplacian(adjacency: &DMatrix<f64>, tol: f64) -> Vec<(f64, bool)> {
        let mut gen = Generator::from_graph_laplacian(adjacency);
        let gap = gen.spectral_gap();
        [0.1, 0.3, 0.5, 0.7, 0.9]
            .iter()
            .map(|&f| {
                let lambda = f * gap;
                let ok = Self::verify_identity(&mut gen, lambda, tol).unwrap_or(false);
                (lambda, ok)
            })
            .collect()
    }
}
