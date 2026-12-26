//! Resolvent Sensitivity: ‖R(λ)‖ = 1/dist(λ, σ(L))

use crate::Generator;
use nalgebra::DMatrix;

pub struct ResolventSensitivity;

impl ResolventSensitivity {
    /// Compute resolvent (λI - L)⁻¹
    pub fn resolvent_real(generator: &Generator, lambda: f64) -> Option<DMatrix<f64>> {
        let n = generator.dim();
        let mut a = generator.matrix.clone();
        for i in 0..n {
            a[(i, i)] -= lambda;
        }
        a.try_inverse()
    }

    /// Compute ‖R(λ)‖ as largest singular value
    pub fn resolvent_norm(generator: &Generator, lambda: f64) -> Option<f64> {
        let r = Self::resolvent_real(generator, lambda)?;
        let svd = r.svd(false, false);
        Some(svd.singular_values[0])
    }

    /// dist(λ, σ(L))
    pub fn spectral_distance(generator: &mut Generator, lambda: f64) -> f64 {
        let eigenvalues = &generator.decompose().eigenvalues_real;
        eigenvalues
            .iter()
            .map(|&ev| (ev - lambda).abs())
            .fold(f64::INFINITY, |a, b| a.min(b))
    }

    /// Verify ‖R(λ)‖ ≈ 1/dist(λ, σ(L)) for normal operators
    pub fn verify_identity(generator: &mut Generator, lambda: f64, tol: f64) -> Option<bool> {
        let r_norm = Self::resolvent_norm(generator, lambda)?;
        let dist = Self::spectral_distance(generator, lambda);
        let expected = 1.0 / dist;
        Some((r_norm - expected).abs() / expected.max(1e-10) < tol)
    }

    /// Sensitivity curve
    pub fn sensitivity_curve(generator: &mut Generator, n_points: usize) -> Vec<(f64, f64)> {
        let gap = generator.spectral_gap();
        let mut result = Vec::new();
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
        if gap <= 0.0 {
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
