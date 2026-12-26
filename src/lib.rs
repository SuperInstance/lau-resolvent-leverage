//! # lau-resolvent-leverage
//!
//! Resolvent Leverage Theorem (Still-Point Identity)

pub mod analysis;
pub mod collapse;
pub mod dirichlet;
pub mod gap_engineering;
pub mod mutual_constitution;
pub mod non_normal;
pub mod resolvent;
pub mod riesz;
pub mod slow_mode;
pub mod spectral_gap;

pub use analysis::CrateAnalysis;
pub use collapse::CollapseRate;
pub use dirichlet::DirichletForm;
pub use gap_engineering::GapEngineering;
pub use mutual_constitution::MutualConstitution;
pub use non_normal::PseudospectralLeverage;
pub use resolvent::ResolventSensitivity;
pub use riesz::RieszProjection;
pub use slow_mode::SlowModeSteering;
pub use spectral_gap::SpectralGap;

use nalgebra::DMatrix;
use serde::{Deserialize, Serialize};

/// Largest number of points a curve or simulation will produce.
pub const MAX_POINTS: usize = 10_000;

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

/// Spectral decomposition result
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpectralDecomposition {
    pub eigenvalues_real: Vec<f64>,
    pub eigenvalues_imag: Vec<f64>,
    pub spectral_gap: f64,
    pub kernel_dim: usize,
}

/// A generator L with isolated kernel and spectral gap
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Generator {
    pub matrix: DMatrix<f64>,
    #[serde(skip)]
    pub decomposition: Option<SpectralDecomposition>,
}

impl Generator {
    pub fn new(matrix: DMatrix<f64>) -> Self {
        Self {
            matrix,
            decomposition: None,
        }
    }

    /// L = D - A. A non-square adjacency matrix gives a generator of NaN, for
    /// which nothing is known.
    pub fn from_graph_laplacian(adjacency: &DMatrix<f64>) -> Self {
        let (n, m) = adjacency.shape();
        if n != m {
            return Self::new(DMatrix::from_element(n, m, f64::NAN));
        }
        let mut laplacian = -adjacency;
        for i in 0..n {
            laplacian[(i, i)] = adjacency.row(i).sum() - adjacency[(i, i)];
        }
        Self::new(laplacian)
    }

    pub fn dim(&self) -> usize {
        self.matrix.nrows()
    }

    /// Square, non-empty and finite.
    pub fn is_valid(&self) -> bool {
        self.matrix.is_square()
            && !self.matrix.is_empty()
            && self.matrix.iter().all(|x| x.is_finite())
    }

    /// Equal to its transpose, up to rounding.
    pub fn is_symmetric(&self) -> bool {
        self.is_valid() && symmetric(&self.matrix)
    }

    /// Eigenvalues (sorted by real part), dimension of the kernel, and the
    /// smallest modulus of a non-zero eigenvalue. The gap is infinite if every
    /// eigenvalue is zero, and NaN if it is not known: an invalid matrix, no
    /// convergence, or a zero eigenvalue with a Jordan block. Recomputed on
    /// every call, because `matrix` is public.
    pub fn decompose(&mut self) -> &SpectralDecomposition {
        let d = self.spectrum();
        self.decomposition.insert(d)
    }

    fn spectrum(&self) -> SpectralDecomposition {
        let unknown = SpectralDecomposition {
            eigenvalues_real: vec![],
            eigenvalues_imag: vec![],
            spectral_gap: f64::NAN,
            kernel_dim: 0,
        };
        let Some(mut values) = self.complex_eigenvalues() else {
            return unknown;
        };
        values.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
        let kernel_dim = self.kernel().len();
        let spectral_gap = match self.nonzero_eigenvalues() {
            Some(rest) => rest
                .iter()
                .map(|&(re, im)| re.hypot(im))
                .fold(f64::INFINITY, f64::min),
            None => f64::NAN,
        };
        SpectralDecomposition {
            eigenvalues_real: values.iter().map(|v| v.0).collect(),
            eigenvalues_imag: values.iter().map(|v| v.1).collect(),
            spectral_gap,
            kernel_dim,
        }
    }

    fn complex_eigenvalues(&self) -> Option<Vec<(f64, f64)>> {
        if !self.is_valid() {
            return None;
        }
        if symmetric(&self.matrix) {
            let eigen = self
                .matrix
                .clone()
                .try_symmetric_eigen(f64::EPSILON, 100_000)?;
            return Some(eigen.eigenvalues.iter().map(|&v| (v, 0.0)).collect());
        }
        // A shift keeps the QR iteration from stalling on permutation-like input.
        let n = self.dim();
        let shift = 0.3141 * self.matrix.norm();
        let shifted = &self.matrix + DMatrix::identity(n, n) * shift;
        let schur = shifted.try_schur(f64::EPSILON, 100_000)?;
        Some(
            schur
                .complex_eigenvalues()
                .iter()
                .map(|v| (v.re - shift, v.im))
                .collect(),
        )
    }

    /// The eigenvalues other than the zero ones; `None` if the zero eigenvalue
    /// is not semisimple or the spectrum is not known.
    pub(crate) fn nonzero_eigenvalues(&self) -> Option<Vec<(f64, f64)>> {
        let mut values = self.complex_eigenvalues()?;
        let kernel = self.kernel().len();
        if kernel > 0 && self.projector().is_none() {
            return None;
        }
        values.sort_by(|a, b| a.0.hypot(a.1).total_cmp(&b.0.hypot(b.1)));
        Some(values.split_off(kernel.min(values.len())))
    }

    /// The slowest decay rate of e^(-tL) away from the kernel: the smallest
    /// real part of a non-zero eigenvalue. NaN if not known.
    pub fn decay_rate(&self) -> f64 {
        match self.nonzero_eigenvalues() {
            Some(v) => v.iter().map(|v| v.0).fold(f64::INFINITY, f64::min),
            None => f64::NAN,
        }
    }

    /// Real parts of the eigenvalues, sorted.
    pub fn eigenvalues(&mut self) -> &[f64] {
        &self.decompose().eigenvalues_real
    }

    pub fn spectral_gap(&mut self) -> f64 {
        self.decompose().spectral_gap
    }

    /// Orthonormal basis of the null space; empty for an invalid matrix.
    pub fn kernel(&self) -> Vec<nalgebra::DVector<f64>> {
        null_space(&self.matrix).unwrap_or_default()
    }

    /// The spectral projector onto ker(L) along im(L), if there is one.
    fn projector(&self) -> Option<DMatrix<f64>> {
        if !self.is_valid() {
            return None;
        }
        let n = self.dim();
        let right = null_space(&self.matrix)?;
        if right.is_empty() {
            return Some(DMatrix::zeros(n, n));
        }
        let left = null_space(&self.matrix.transpose())?;
        if left.len() != right.len() {
            return None;
        }
        let v = DMatrix::from_columns(&right);
        let w = DMatrix::from_columns(&left).transpose();
        let pairing = &w * &v;
        let singular = pairing.clone().svd(false, false).singular_values;
        if singular.min() <= 1e-8 {
            return None;
        }
        Some(&v * pairing.try_inverse()? * w)
    }

    /// The projector onto ker(L) (orthogonal when L is symmetric). All NaN if
    /// it does not exist or is not known.
    pub fn image_e(&mut self) -> DMatrix<f64> {
        let (n, m) = self.matrix.shape();
        self.projector()
            .unwrap_or_else(|| DMatrix::from_element(n, m, f64::NAN))
    }
}

fn symmetric(m: &DMatrix<f64>) -> bool {
    m.is_square() && (m - m.transpose()).amax() <= 1e-12 * m.amax()
}

fn null_space(m: &DMatrix<f64>) -> Option<Vec<nalgebra::DVector<f64>>> {
    if !m.is_square() || m.is_empty() || m.iter().any(|x| !x.is_finite()) {
        return None;
    }
    let svd = m.clone().try_svd(false, true, f64::EPSILON, 100_000)?;
    let v_t = svd.v_t?;
    let tol = 1e-10 * svd.singular_values.max();
    Some(
        (0..svd.singular_values.len())
            .filter(|&i| svd.singular_values[i] <= tol)
            .map(|i| v_t.row(i).transpose())
            .collect(),
    )
}
