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

    pub fn from_graph_laplacian(adjacency: &DMatrix<f64>) -> Self {
        let n = adjacency.nrows();
        let mut laplacian = DMatrix::zeros(n, n);
        for i in 0..n {
            let degree: f64 = (0..n).map(|j| adjacency[(i, j)]).sum();
            for j in 0..n {
                if i == j {
                    laplacian[(i, j)] = degree;
                } else {
                    laplacian[(i, j)] = -adjacency[(i, j)];
                }
            }
        }
        Self::new(laplacian)
    }

    pub fn dim(&self) -> usize {
        self.matrix.nrows()
    }

    pub fn decompose(&mut self) -> &SpectralDecomposition {
        if self.decomposition.is_some() {
            return self.decomposition.as_ref().unwrap();
        }
        let eigen = self.matrix.clone().symmetric_eigen();
        let eigenvalues_real: Vec<f64> = eigen.eigenvalues.iter().cloned().collect();
        let n = eigenvalues_real.len();
        let eigenvalues_imag = vec![0.0; n];

        let kernel_dim = eigenvalues_real
            .iter()
            .filter(|&&ev| ev.abs() < 1e-8)
            .count();
        let spectral_gap = eigenvalues_real
            .iter()
            .filter(|&&ev| ev.abs() >= 1e-8)
            .map(|&ev| ev.abs())
            .fold(f64::INFINITY, |a, b| a.min(b));

        self.decomposition = Some(SpectralDecomposition {
            eigenvalues_real,
            eigenvalues_imag,
            spectral_gap,
            kernel_dim,
        });
        self.decomposition.as_ref().unwrap()
    }

    pub fn eigenvalues(&mut self) -> &[f64] {
        &self.decompose().eigenvalues_real
    }

    pub fn spectral_gap(&mut self) -> f64 {
        self.decompose().spectral_gap
    }

    pub fn kernel(&self) -> Vec<nalgebra::DVector<f64>> {
        let svd = self.matrix.clone().svd(true, true);
        let singular_values = svd.singular_values;
        let v_t = svd.v_t.unwrap();
        let mut kernel_basis = Vec::new();
        for i in 0..singular_values.len() {
            if singular_values[i] < 1e-8 {
                let v = v_t.row(i).transpose();
                let v_vec: nalgebra::DVector<f64> = v.into();
                kernel_basis.push(v_vec);
            }
        }
        kernel_basis
    }

    /// Compute the orthogonal projector onto ker(L) via symmetric eigendecomposition
    pub fn image_e(&mut self) -> DMatrix<f64> {
        let eigen = self.matrix.clone().symmetric_eigen();
        let n = self.dim();
        let mut projection = DMatrix::zeros(n, n);

        for (idx, &ev) in eigen.eigenvalues.iter().enumerate() {
            if ev.abs() < 1e-8 {
                let v = eigen.eigenvectors.column(idx);
                for i in 0..n {
                    for j in 0..n {
                        projection[(i, j)] += v[i] * v[j];
                    }
                }
            }
        }
        projection
    }
}
