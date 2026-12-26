//! Dirichlet Form: E(f,f) = ⟨f, Lf⟩ vanishes on im(e) = ker(L)

use crate::Generator;
use nalgebra::DVector;

pub struct DirichletForm;

impl DirichletForm {
    /// ⟨f, Lf⟩; NaN if the sizes do not match.
    pub fn compute(generator: &Generator, f: &DVector<f64>) -> f64 {
        Self::compute_bilinear(generator, f, f)
    }

    pub fn compute_bilinear(generator: &Generator, f: &DVector<f64>, g: &DVector<f64>) -> f64 {
        if !generator.is_valid() || f.len() != generator.dim() || g.len() != generator.dim() {
            return f64::NAN;
        }
        f.dot(&(&generator.matrix * g))
    }

    /// Whether "f is in the kernel" and "f has zero energy" agree for this f.
    pub fn verify_zero_work(generator: &mut Generator, f: &DVector<f64>, tol: f64) -> bool {
        let energy = Self::compute(generator, f);
        if !energy.is_finite() {
            return false;
        }
        let scale = tol * generator.matrix.norm().max(1e-10);
        let lf = &generator.matrix * f;
        (lf.norm() < scale) == (energy.abs() < scale)
    }

    /// False if the kernel is empty.
    pub fn verify_kernel_zero_work(generator: &mut Generator, tol: f64) -> bool {
        let kernel = generator.kernel();
        !kernel.is_empty()
            && kernel
                .iter()
                .all(|v| Self::compute(generator, v).abs() < tol)
    }

    /// Five sample vectors orthogonal to the kernel all have non-zero energy.
    /// False if none could be sampled. A sample, not a proof.
    pub fn verify_nonzero_energy(generator: &mut Generator, tol: f64) -> bool {
        if !generator.is_valid() {
            return false;
        }
        let n = generator.dim();
        let kernel = generator.kernel();
        let mut tested = false;
        for trial in 0..5 {
            let mut f = DVector::from_fn(n, |i, _| ((i + trial + 1) * 7 + trial * 13) as f64);
            for kv in &kernel {
                let proj = f.dot(kv) / kv.dot(kv);
                f -= proj * kv;
            }
            if f.norm() < 1e-10 {
                continue;
            }
            tested = true;
            if !matches!(Self::compute(generator, &f).abs(), e if e >= tol) {
                return false;
            }
        }
        tested
    }

    /// The extreme energies of unit vectors: eigenvalues of (L + Lᵀ)/2, sorted.
    /// They are the eigenvalues of L when L is symmetric.
    pub fn energy_spectrum(generator: &mut Generator) -> Vec<f64> {
        if !generator.is_valid() {
            return vec![];
        }
        let part = (&generator.matrix + generator.matrix.transpose()) * 0.5;
        Generator::new(part).eigenvalues().to_vec()
    }

    /// Whether ⟨f, Lf⟩ >= -tol‖f‖² for every f, decided from the spectrum of the
    /// symmetric part. `_n_samples` is no longer used.
    pub fn verify_psd(generator: &Generator, _n_samples: usize, tol: f64) -> bool {
        Self::energy_spectrum(&mut generator.clone())
            .first()
            .is_some_and(|&least| least >= -tol)
    }
}
