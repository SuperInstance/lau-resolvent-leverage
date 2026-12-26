//! Dirichlet Form: E(f,f) = ⟨f, Lf⟩ vanishes on im(e) = ker(L)

use crate::Generator;
use nalgebra::DVector;

pub struct DirichletForm;

impl DirichletForm {
    pub fn compute(generator: &Generator, f: &DVector<f64>) -> f64 {
        let lf = &generator.matrix * f;
        f.dot(&lf)
    }

    pub fn compute_bilinear(generator: &Generator, f: &DVector<f64>, g: &DVector<f64>) -> f64 {
        let lg = &generator.matrix * g;
        f.dot(&lg)
    }

    pub fn verify_zero_work(generator: &mut Generator, f: &DVector<f64>, tol: f64) -> bool {
        let energy = Self::compute(generator, f);
        let lf = &generator.matrix * f;
        let in_kernel = lf.norm() < tol * generator.matrix.norm().max(1e-10);
        let zero_energy = energy.abs() < tol * generator.matrix.norm().max(1e-10);
        in_kernel == zero_energy
    }

    pub fn verify_kernel_zero_work(generator: &mut Generator, tol: f64) -> bool {
        let kernel = generator.kernel();
        kernel.iter().all(|v| {
            let v = nalgebra::DVector::from_vec(v.iter().cloned().collect());
            let energy = Self::compute(generator, &v);
            energy.abs() < tol
        })
    }

    pub fn verify_nonzero_energy(generator: &mut Generator, tol: f64) -> bool {
        let n = generator.dim();
        let kernel = generator.kernel();
        for trial in 0..5 {
            let mut f = DVector::from_fn(n, |i, _| ((i + trial + 1) * 7 + trial * 13) as f64);
            for kv in &kernel {
                let kv = nalgebra::DVector::from_vec(kv.iter().cloned().collect());
                let proj = f.dot(&kv) / kv.dot(&kv);
                f -= proj * kv;
            }
            if f.norm() < 1e-10 {
                continue;
            }
            let energy = Self::compute(generator, &f);
            if energy.abs() < tol {
                return false;
            }
        }
        true
    }

    pub fn energy_spectrum(generator: &mut Generator) -> Vec<f64> {
        generator.eigenvalues().to_vec()
    }

    pub fn verify_psd(generator: &Generator, n_samples: usize, tol: f64) -> bool {
        let n = generator.dim();
        (0..n_samples).all(|k| {
            let f = DVector::from_fn(n, |i, _| ((i * 17 + k * 31 + 1) % 100) as f64 / 10.0);
            let energy = Self::compute(generator, &f);
            energy >= -tol
        })
    }
}
