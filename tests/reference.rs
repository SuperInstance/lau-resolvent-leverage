//! Results compared with closed forms and with matrices of known spectrum.
use lau_resolvent_leverage::*;
use nalgebra::{dmatrix, DMatrix};

fn rng(mut seed: u64) -> impl FnMut() -> f64 {
    move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 40) % 2001) as f64 / 1000.0 - 1.0
    }
}

/// L = S D S^-1 with a chosen diagonal D, S well conditioned but not orthogonal.
fn with_spectrum(
    d: &[f64],
    next: &mut impl FnMut() -> f64,
) -> (DMatrix<f64>, DMatrix<f64>, DMatrix<f64>) {
    let n = d.len();
    let s = DMatrix::from_fn(n, n, |i, j| if i == j { 3.0 } else { next() * 0.6 });
    let inv = s.clone().try_inverse().unwrap();
    let diag = DMatrix::from_diagonal(&nalgebra::DVector::from_row_slice(d));
    (&s * diag * &inv, s, inv)
}

#[test]
fn non_symmetric_matrices_of_known_spectrum() {
    let mut next = rng(5);
    let d = [0.0, 1.0, 2.5, 4.0];
    for _ in 0..50 {
        let (l, s, inv) = with_spectrum(&d, &mut next);
        let mut gen = Generator::new(l);
        assert_eq!(gen.kernel().len(), 1);
        assert!((gen.spectral_gap() - 1.0).abs() < 1e-7);
        // Projector and semigroup from the known eigen-decomposition.
        let keep = |f: &dyn Fn(f64) -> f64| {
            let values = nalgebra::DVector::from_iterator(4, d.iter().map(|&x| f(x)));
            &s * DMatrix::from_diagonal(&values) * &inv
        };
        let e = RieszProjection::compute(&mut gen);
        assert!((&e - keep(&|x| f64::from(x == 0.0))).norm() < 1e-8);
        let t = 0.7;
        let want = keep(&|x| (-t * x).exp());
        assert!((CollapseRate::semigroup(&gen, t) - want).norm() < 1e-8);
    }
}

#[test]
fn stiff_semigroup_is_accurate() {
    let gen = Generator::new(dmatrix![0.0, 0.0, 0.0; 0.0, 1.0, 0.0; 0.0, 0.0, 100.0]);
    let sg = CollapseRate::semigroup(&gen, 1.0);
    let want = dmatrix![1.0, 0.0, 0.0; 0.0, (-1.0f64).exp(), 0.0; 0.0, 0.0, (-100.0f64).exp()];
    assert!((sg - want).norm() < 1e-9);
}

#[test]
fn directed_cycle_has_complex_eigenvalues() {
    // I - P has eigenvalues 0 and 3/2 ± i sqrt(3)/2.
    let mut gen = Generator::new(dmatrix![1.0, -1.0, 0.0; 0.0, 1.0, -1.0; -1.0, 0.0, 1.0]);
    assert!((gen.spectral_gap() - 3f64.sqrt()).abs() < 1e-9);
    // It is normal, so the resolvent identity holds.
    assert_eq!(
        ResolventSensitivity::verify_identity(&mut gen, 0.5, 1e-9),
        Some(true)
    );
}

#[test]
fn unsymmetric_example() {
    let mut gen = Generator::new(dmatrix![1.0, -1.0; -2.0, 2.0]);
    assert_eq!(gen.decompose().kernel_dim, 1);
    assert!((gen.spectral_gap() - 3.0).abs() < 1e-9);
}

#[test]
fn a_perturbation_within_half_the_gap_obeys_the_bound() {
    let mut next = rng(6);
    let adj =
        dmatrix![0.0, 1.0, 1.0, 0.0; 1.0, 0.0, 1.0, 0.0; 1.0, 1.0, 0.0, 1.0; 0.0, 0.0, 1.0, 0.0];
    let mut gen = Generator::from_graph_laplacian(&adj);
    for _ in 0..100 {
        let raw = DMatrix::from_fn(4, 4, |_, _| next() * 0.05);
        let delta = &raw + raw.transpose();
        assert!(SpectralGap::verify_stability(&mut gen, &delta).bound_satisfied);
    }
}

#[test]
fn nan_is_never_a_pass() {
    let mut gen = Generator::new(DMatrix::from_element(2, 2, f64::NAN));
    assert!(gen.spectral_gap().is_nan());
    assert!(!MutualConstitution::verify(&mut gen));
    assert!(!DirichletForm::verify_kernel_zero_work(&mut gen, 1e-6));
    assert!(!DirichletForm::verify_nonzero_energy(&mut gen, 1e-6));
    assert!(!DirichletForm::verify_psd(&gen, 10, 1e-6));
}
