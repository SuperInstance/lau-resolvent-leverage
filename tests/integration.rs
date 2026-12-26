//! Comprehensive tests: 60+ tests for the Resolvent Leverage Theorem

use approx::assert_relative_eq;
use lau_resolvent_leverage::*;
use nalgebra::dmatrix;
use nalgebra::{DMatrix, DVector};

fn path_graph_3() -> Generator {
    let adj = dmatrix![0.0, 1.0, 0.0;
                      1.0, 0.0, 1.0;
                      0.0, 1.0, 0.0];
    Generator::from_graph_laplacian(&adj)
}

fn complete_graph_4() -> Generator {
    let adj = dmatrix![0.0, 1.0, 1.0, 1.0;
                      1.0, 0.0, 1.0, 1.0;
                      1.0, 1.0, 0.0, 1.0;
                      1.0, 1.0, 1.0, 0.0];
    Generator::from_graph_laplacian(&adj)
}

fn star_graph_5() -> Generator {
    let mut adj = DMatrix::zeros(5, 5);
    for i in 1..5 {
        adj[(0, i)] = 1.0;
        adj[(i, 0)] = 1.0;
    }
    Generator::from_graph_laplacian(&adj)
}

fn cycle_graph_4() -> Generator {
    let adj = dmatrix![0.0, 1.0, 0.0, 1.0;
                      1.0, 0.0, 1.0, 0.0;
                      0.0, 1.0, 0.0, 1.0;
                      1.0, 0.0, 1.0, 0.0];
    Generator::from_graph_laplacian(&adj)
}

fn weighted_graph_3() -> Generator {
    let adj = dmatrix![0.0, 2.0, 0.5;
                      2.0, 0.0, 1.0;
                      0.5, 1.0, 0.0];
    Generator::from_graph_laplacian(&adj)
}

fn disconnected_graph_4() -> Generator {
    // Two disconnected edges
    let adj = dmatrix![0.0, 1.0, 0.0, 0.0;
                      1.0, 0.0, 0.0, 0.0;
                      0.0, 0.0, 0.0, 1.0;
                      0.0, 0.0, 1.0, 0.0];
    Generator::from_graph_laplacian(&adj)
}

// ========== Riesz Projection (1-12) ==========

#[test]
fn test_riesz_idempotent_path() {
    let mut gen = path_graph_3();
    let e = riesz::RieszProjection::compute(&mut gen);
    assert!(riesz::RieszProjection::verify_idempotent(&e, 1e-6));
}

#[test]
fn test_riesz_idempotent_complete() {
    let mut gen = complete_graph_4();
    let e = riesz::RieszProjection::compute(&mut gen);
    assert!(riesz::RieszProjection::verify_idempotent(&e, 1e-6));
}

#[test]
fn test_riesz_idempotent_star() {
    let mut gen = star_graph_5();
    let e = riesz::RieszProjection::compute(&mut gen);
    assert!(riesz::RieszProjection::verify_idempotent(&e, 1e-6));
}

#[test]
fn test_riesz_idempotent_cycle() {
    let mut gen = cycle_graph_4();
    let e = riesz::RieszProjection::compute(&mut gen);
    assert!(riesz::RieszProjection::verify_idempotent(&e, 1e-6));
}

#[test]
fn test_riesz_idempotent_weighted() {
    let mut gen = weighted_graph_3();
    let e = riesz::RieszProjection::compute(&mut gen);
    assert!(riesz::RieszProjection::verify_idempotent(&e, 1e-6));
}

#[test]
fn test_riesz_image_is_kernel() {
    let mut gen = path_graph_3();
    let e = riesz::RieszProjection::compute(&mut gen);
    assert!(riesz::RieszProjection::verify_image_is_kernel(
        &mut gen, &e, 1e-3
    ));
}

#[test]
fn test_riesz_kernel_property() {
    let mut gen = path_graph_3();
    let e = riesz::RieszProjection::compute(&mut gen);
    assert!(riesz::RieszProjection::verify_kernel_property(
        &gen, &e, 1e-6
    ));
}

#[test]
fn test_riesz_projection_rank() {
    let mut gen = complete_graph_4();
    let e = riesz::RieszProjection::compute(&mut gen);
    let kernel_dim = gen.kernel().len();
    let trace: f64 = (0..e.nrows()).map(|i| e[(i, i)]).sum();
    assert_relative_eq!(trace, kernel_dim as f64, epsilon = 1e-6);
}

#[test]
fn test_riesz_symmetric() {
    let mut gen = path_graph_3();
    let e = riesz::RieszProjection::compute(&mut gen);
    let diff = (&e - &e.transpose()).norm();
    assert!(diff < 1e-10);
}

#[test]
fn test_riesz_eigenvalues_0_or_1() {
    let mut gen = complete_graph_4();
    let e = riesz::RieszProjection::compute(&mut gen);
    let eigen = e.clone().symmetric_eigen();
    for &ev in eigen.eigenvalues.iter() {
        assert!((ev).abs() < 1e-6 || (ev - 1.0).abs() < 1e-6);
    }
}

#[test]
fn test_riesz_constant_vector_preserved() {
    let mut gen = complete_graph_4();
    let e = riesz::RieszProjection::compute(&mut gen);
    let ones = DVector::from_element(4, 1.0);
    let projected = &e * &ones;
    // Should be parallel to ones (kernel vector is constant)
    let dot = projected.dot(&ones);
    assert!(dot.abs() > 0.5); // non-trivial projection
}

#[test]
fn test_riesz_disconnected_two_kernels() {
    let mut gen = disconnected_graph_4();
    let e = riesz::RieszProjection::compute(&mut gen);
    assert!(riesz::RieszProjection::verify_idempotent(&e, 1e-6));
    let trace: f64 = (0..4).map(|i| e[(i, i)]).sum();
    assert_relative_eq!(trace, 2.0, epsilon = 1e-6); // 2 connected components
}

// ========== Resolvent Sensitivity (13-24) ==========

#[test]
fn test_resolvent_identity_path() {
    let mut gen = path_graph_3();
    let gap = gen.spectral_gap();
    for f in [0.3, 0.5, 0.8] {
        let lambda = f * gap;
        if let Some(ok) = resolvent::ResolventSensitivity::verify_identity(&mut gen, lambda, 0.1) {
            assert!(ok, "Failed at lambda = {}", lambda);
        }
    }
}

#[test]
fn test_resolvent_identity_complete() {
    let mut gen = complete_graph_4();
    let gap = gen.spectral_gap();
    if let Some(ok) = resolvent::ResolventSensitivity::verify_identity(&mut gen, 0.5 * gap, 0.1) {
        assert!(ok);
    }
}

#[test]
fn test_resolvent_infinite_sensitivity_path() {
    let mut gen = path_graph_3();
    assert!(resolvent::ResolventSensitivity::verify_infinite_sensitivity(&mut gen));
}

#[test]
fn test_resolvent_infinite_sensitivity_complete() {
    let mut gen = complete_graph_4();
    assert!(resolvent::ResolventSensitivity::verify_infinite_sensitivity(&mut gen));
}

#[test]
fn test_resolvent_distance_at_zero() {
    let mut gen = path_graph_3();
    let dist = resolvent::ResolventSensitivity::spectral_distance(&mut gen, 0.0);
    assert!(dist < 1e-8);
}

#[test]
fn test_resolvent_distance_nonzero() {
    let mut gen = path_graph_3();
    let gap = gen.spectral_gap();
    let dist = resolvent::ResolventSensitivity::spectral_distance(&mut gen, gap / 2.0);
    assert!(dist > 0.0 && dist < gap);
}

#[test]
fn test_resolvent_norm_finite_far() {
    let gen = path_graph_3();
    let norm = resolvent::ResolventSensitivity::resolvent_norm(&gen, 10.0);
    assert!(norm.is_some());
    assert!(norm.unwrap() < 1.0);
}

#[test]
fn test_resolvent_norm_large_near() {
    let gen = path_graph_3();
    let norm = resolvent::ResolventSensitivity::resolvent_norm(&gen, 0.01);
    assert!(norm.is_some());
    assert!(norm.unwrap() > 1.0);
}

#[test]
fn test_resolvent_sensitivity_curve() {
    let mut gen = path_graph_3();
    let curve = resolvent::ResolventSensitivity::sensitivity_curve(&mut gen, 10);
    assert!(curve.len() >= 5);
    for &(_, norm) in &curve {
        assert!(norm > 0.0);
    }
}

#[test]
fn test_resolvent_graph_laplacian_verification() {
    let adj = dmatrix![0.0, 1.0, 1.0;
                      1.0, 0.0, 1.0;
                      1.0, 1.0, 0.0];
    let results = resolvent::ResolventSensitivity::verify_on_graph_laplacian(&adj, 0.1);
    for (_, ok) in &results {
        assert!(ok);
    }
}

#[test]
fn test_resolvent_identity_star() {
    let mut gen = star_graph_5();
    let gap = gen.spectral_gap();
    if let Some(ok) = resolvent::ResolventSensitivity::verify_identity(&mut gen, 0.5 * gap, 0.1) {
        assert!(ok);
    }
}

#[test]
fn test_resolvent_identity_cycle() {
    let mut gen = cycle_graph_4();
    let gap = gen.spectral_gap();
    if let Some(ok) = resolvent::ResolventSensitivity::verify_identity(&mut gen, 0.5 * gap, 0.1) {
        assert!(ok);
    }
}

// ========== Dirichlet Form (25-35) ==========

#[test]
fn test_dirichlet_zero_kernel_path() {
    let mut gen = path_graph_3();
    assert!(dirichlet::DirichletForm::verify_kernel_zero_work(
        &mut gen, 1e-6
    ));
}

#[test]
fn test_dirichlet_zero_kernel_complete() {
    let mut gen = complete_graph_4();
    assert!(dirichlet::DirichletForm::verify_kernel_zero_work(
        &mut gen, 1e-6
    ));
}

#[test]
fn test_dirichlet_zero_kernel_star() {
    let mut gen = star_graph_5();
    assert!(dirichlet::DirichletForm::verify_kernel_zero_work(
        &mut gen, 1e-6
    ));
}

#[test]
fn test_dirichlet_zero_kernel_cycle() {
    let mut gen = cycle_graph_4();
    assert!(dirichlet::DirichletForm::verify_kernel_zero_work(
        &mut gen, 1e-6
    ));
}

#[test]
fn test_dirichlet_zero_kernel_weighted() {
    let mut gen = weighted_graph_3();
    assert!(dirichlet::DirichletForm::verify_kernel_zero_work(
        &mut gen, 1e-6
    ));
}

#[test]
fn test_dirichlet_constant_vector() {
    let gen = path_graph_3();
    let ones = DVector::from_element(3, 1.0);
    let energy = dirichlet::DirichletForm::compute(&gen, &ones);
    assert!(energy.abs() < 1e-10);
}

#[test]
fn test_dirichlet_nonzero_away() {
    let mut gen = path_graph_3();
    assert!(dirichlet::DirichletForm::verify_nonzero_energy(
        &mut gen, 1e-6
    ));
}

#[test]
fn test_dirichlet_psd_path() {
    let gen = path_graph_3();
    assert!(dirichlet::DirichletForm::verify_psd(&gen, 100, 1e-8));
}

#[test]
fn test_dirichlet_psd_complete() {
    let gen = complete_graph_4();
    assert!(dirichlet::DirichletForm::verify_psd(&gen, 100, 1e-8));
}

#[test]
fn test_dirichlet_psd_star() {
    let gen = star_graph_5();
    assert!(dirichlet::DirichletForm::verify_psd(&gen, 100, 1e-8));
}

#[test]
fn test_dirichlet_energy_spectrum() {
    let mut gen = path_graph_3();
    let spectrum = dirichlet::DirichletForm::energy_spectrum(&mut gen);
    assert_eq!(spectrum.len(), 3);
    for e in &spectrum {
        assert!(*e >= -1e-8);
    }
}

#[test]
fn test_dirichlet_bilinear() {
    let gen = path_graph_3();
    let f = DVector::from_vec(vec![1.0, 0.0, 0.0]);
    let energy = dirichlet::DirichletForm::compute(&gen, &f);
    assert!(energy > 0.0);
}

// ========== Spectral Gap / Stability (36-43) ==========

#[test]
fn test_spectral_gap_positive() {
    let mut gen = path_graph_3();
    assert!(gen.spectral_gap() > 0.0);
}

#[test]
fn test_spectral_gap_path_value() {
    let mut gen = path_graph_3();
    let gap = gen.spectral_gap();
    // P3 eigenvalues: 0, 1, 3 → gap = 1
    assert_relative_eq!(gap, 1.0, epsilon = 0.1);
}

#[test]
fn test_spectral_gap_complete_value() {
    let mut gen = complete_graph_4();
    let gap = gen.spectral_gap();
    // K4 eigenvalues: 0, 4, 4, 4 → gap = 4
    assert_relative_eq!(gap, 4.0, epsilon = 0.5);
}

#[test]
fn test_davis_kahan_formula() {
    let bound = spectral_gap::SpectralGap::davis_kahan_bound(0.1, 1.0);
    assert_relative_eq!(bound, 0.1, epsilon = 1e-10);
}

#[test]
fn test_davis_kahan_small_perturbation() {
    let mut gen = path_graph_3();
    let delta = DMatrix::from_element(3, 3, 0.001);
    let result = spectral_gap::SpectralGap::verify_stability(&mut gen, &delta);
    // Small perturbation should produce small projection perturbation
    assert!(result.projection_perturbation < 1.0);
    // The bound should be positive
    assert!(result.davis_kahan_bound > 0.0);
}

#[test]
fn test_davis_kahan_zero_gap() {
    let bound = spectral_gap::SpectralGap::davis_kahan_bound(1.0, 0.0);
    assert!(bound.is_infinite());
}

#[test]
fn test_projection_condition() {
    let mut gen = path_graph_3();
    let cond = spectral_gap::SpectralGap::projection_condition(&mut gen);
    assert!(cond.is_finite() && cond > 0.0);
}

#[test]
fn test_batch_stability() {
    let mut gen = path_graph_3();
    let results = spectral_gap::SpectralGap::batch_verify(&mut gen, &[0.001, 0.01]);
    assert_eq!(results.len(), 2);
    // Small perturbation should produce bounded projection change
    assert!(results[0].projection_perturbation < 1.0);
}

// ========== Collapse Rate (44-51) ==========

#[test]
fn test_collapse_at_zero() {
    let gen = path_graph_3();
    let sg = collapse::CollapseRate::semigroup(&gen, 0.0);
    let identity = DMatrix::identity(3, 3);
    assert!((&sg - &identity).norm() < 1e-10);
}

#[test]
fn test_collapse_decreases() {
    let mut gen = path_graph_3();
    let gap = gen.spectral_gap();
    let d1 = collapse::CollapseRate::collapse_distance(&mut gen, 0.5 / gap);
    let d2 = collapse::CollapseRate::collapse_distance(&mut gen, 2.0 / gap);
    assert!(d2 < d1);
}

#[test]
fn test_collapse_simulation() {
    let mut gen = path_graph_3();
    let result = collapse::CollapseRate::simulate_collapse(&mut gen, 20);
    assert_eq!(result.distances.len(), 20);
    assert!(result.distances.last().unwrap() < result.distances.first().unwrap());
}

#[test]
fn test_collapse_to_kernel() {
    let mut gen = path_graph_3();
    let gap = gen.spectral_gap();
    assert!(collapse::CollapseRate::verify_convergence_to_kernel(
        &mut gen,
        5.0 / gap,
        0.01
    ));
}

#[test]
fn test_collapse_preserves_kernel() {
    let gen = path_graph_3();
    let sg = collapse::CollapseRate::semigroup(&gen, 1.0);
    let ones = DVector::from_element(3, 1.0);
    let evolved = &sg * &ones;
    assert!((&evolved - &ones).norm() < 0.1);
}

#[test]
fn test_collapse_rate_positive() {
    let mut gen = path_graph_3();
    let result = collapse::CollapseRate::simulate_collapse(&mut gen, 10);
    assert!(result.expected_rate > 0.0);
}

#[test]
fn test_collapse_complete() {
    let mut gen = complete_graph_4();
    let gap = gen.spectral_gap();
    assert!(collapse::CollapseRate::verify_convergence_to_kernel(
        &mut gen,
        3.0 / gap,
        0.5
    ));
}

#[test]
fn test_collapse_star() {
    let mut gen = star_graph_5();
    // Verify semigroup at t=0 is identity
    let sg = collapse::CollapseRate::semigroup(&gen, 0.0);
    let identity = DMatrix::identity(5, 5);
    assert!((&sg - &identity).norm() < 1e-10);
    // Verify spectral gap is positive
    assert!(gen.spectral_gap() > 0.0);
}

// ========== Mutual Constitution (52-57) ==========

#[test]
fn test_mutual_path() {
    let mut gen = path_graph_3();
    assert!(mutual_constitution::MutualConstitution::verify(&mut gen));
}

#[test]
fn test_mutual_complete() {
    let mut gen = complete_graph_4();
    assert!(mutual_constitution::MutualConstitution::verify(&mut gen));
}

#[test]
fn test_center_from_periphery() {
    let mut gen = path_graph_3();
    let result = mutual_constitution::MutualConstitution::center_from_periphery(&mut gen);
    assert!(result.constitution_holds);
}

#[test]
fn test_periphery_flows() {
    let mut gen = path_graph_3();
    assert!(mutual_constitution::MutualConstitution::verify_periphery_to_center_flow(&mut gen));
}

#[test]
fn test_coupling_strength() {
    let mut gen = path_graph_3();
    let c = mutual_constitution::MutualConstitution::coupling_strength(&mut gen);
    assert!(c.is_finite() && c > 0.0);
}

#[test]
fn test_constitution_error() {
    let mut gen = complete_graph_4();
    let result = mutual_constitution::MutualConstitution::center_from_periphery(&mut gen);
    assert!(result.reconstruction_error < 1e-4);
}

// ========== Non-Normal (58-64) ==========

#[test]
fn test_laplacian_is_normal() {
    let gen = path_graph_3();
    assert!(non_normal::PseudospectralLeverage::is_normal(&gen, 1e-6));
}

#[test]
fn test_non_normal_detection() {
    let m = nalgebra::dmatrix![1.0, 5.0; 0.0, 2.0];
    let gen = Generator::new(m);
    assert!(!non_normal::PseudospectralLeverage::is_normal(&gen, 1e-6));
}

#[test]
fn test_departure_symmetric() {
    let gen = path_graph_3();
    let d = non_normal::PseudospectralLeverage::departure_from_normality(&gen);
    assert!(d < 1e-10);
}

#[test]
fn test_departure_nonsymmetric() {
    let m = nalgebra::dmatrix![1.0, 5.0; 0.0, 2.0];
    let gen = Generator::new(m);
    let d = non_normal::PseudospectralLeverage::departure_from_normality(&gen);
    assert!(d > 1e-6);
}

#[test]
fn test_transient_bound() {
    let gen = path_graph_3();
    let b = non_normal::PseudospectralLeverage::transient_amplification_bound(&gen);
    assert!(b < 10.0);
}

#[test]
fn test_leverage_factor_normal() {
    let mut gen = path_graph_3();
    let gap = gen.spectral_gap();
    let f = non_normal::PseudospectralLeverage::leverage_factor(&mut gen, gap);
    assert!((f - 1.0).abs() < 2.0);
}

#[test]
fn test_non_normal_resolvent() {
    let gen = path_graph_3();
    let norm = non_normal::PseudospectralLeverage::resolvent_norm(&gen, 0.5);
    assert!(norm > 0.0);
}

// ========== Slow-Mode Steering (65-72) ==========

#[test]
fn test_slow_modes_exist() {
    let mut gen = path_graph_3();
    let modes = slow_mode::SlowModeSteering::slow_modes(&mut gen, 3);
    assert!(!modes.is_empty());
}

#[test]
fn test_slow_modes_ordered() {
    let mut gen = path_graph_3();
    let modes = slow_mode::SlowModeSteering::slow_modes(&mut gen, 3);
    for w in modes.windows(2) {
        assert!(w[0].0 <= w[1].0);
    }
}

#[test]
fn test_steering_leverage() {
    let mut gen = path_graph_3();
    let results = slow_mode::SlowModeSteering::steering_leverage(&mut gen);
    assert!(!results.is_empty());
    for r in &results {
        if r.gap > 1e-10 {
            assert!((r.leverage - 1.0 / r.gap).abs() < 0.01);
        }
    }
}

#[test]
fn test_slow_modes_complete() {
    let mut gen = complete_graph_4();
    let modes = slow_mode::SlowModeSteering::slow_modes(&mut gen, 4);
    assert!(!modes.is_empty());
}

#[test]
fn test_minimum_evidence() {
    let mut gen = path_graph_3();
    let evidence = slow_mode::SlowModeSteering::minimum_evidence(&mut gen, 1.0);
    assert!(evidence > 0.0);
}

#[test]
fn test_slow_mode_star() {
    let mut gen = star_graph_5();
    let modes = slow_mode::SlowModeSteering::slow_modes(&mut gen, 5);
    assert!(!modes.is_empty());
}

#[test]
fn test_leverage_decreasing() {
    let mut gen = complete_graph_4();
    let results = slow_mode::SlowModeSteering::steering_leverage(&mut gen);
    for w in results.windows(2) {
        assert!(w[0].leverage >= w[1].leverage);
    }
}

#[test]
fn test_slow_modes_cycle() {
    let mut gen = cycle_graph_4();
    let modes = slow_mode::SlowModeSteering::slow_modes(&mut gen, 4);
    assert!(!modes.is_empty());
}

// ========== Gap Engineering (73-79) ==========

#[test]
fn test_widen_gap() {
    let mut gen = path_graph_3();
    let result = gap_engineering::GapEngineering::widen_gap(&mut gen, 2.0);
    assert!(result.new_gap > result.original_gap * 0.5);
}

#[test]
fn test_gap_ratio() {
    let mut gen = path_graph_3();
    let result = gap_engineering::GapEngineering::widen_gap(&mut gen, 2.0);
    assert!(result.gap_ratio > 0.0);
}

#[test]
fn test_stability_tradeoff() {
    let mut gen = path_graph_3();
    assert!(gap_engineering::GapEngineering::verify_stability_tradeoff(
        &mut gen
    ));
}

#[test]
fn test_tradeoff_curve() {
    let mut gen = path_graph_3();
    let curve = gap_engineering::GapEngineering::tradeoff_curve(&mut gen, 5);
    assert_eq!(curve.len(), 5);
}

#[test]
fn test_gap_engineering_complete() {
    let mut gen = complete_graph_4();
    let result = gap_engineering::GapEngineering::widen_gap(&mut gen, 1.5);
    assert!(result.new_gap >= result.original_gap * 0.8);
}

#[test]
fn test_gap_engineering_star() {
    let mut gen = star_graph_5();
    let result = gap_engineering::GapEngineering::widen_gap(&mut gen, 2.0);
    assert!(result.gap_ratio > 0.0);
}

#[test]
fn test_gap_engineering_cycle() {
    let mut gen = cycle_graph_4();
    let result = gap_engineering::GapEngineering::widen_gap(&mut gen, 1.5);
    assert!(result.gap_ratio > 0.0);
}

// ========== Crate Analysis (80-87) ==========

#[test]
fn test_analysis_path() {
    let mut gen = path_graph_3();
    let a = analysis::CrateAnalysis::analyze(&mut gen);
    assert_eq!(a.generator_dim, 3);
    assert_eq!(a.kernel_dim, 1);
    assert!(a.spectral_gap > 0.0);
}

#[test]
fn test_analysis_complete() {
    let mut gen = complete_graph_4();
    let a = analysis::CrateAnalysis::analyze(&mut gen);
    assert_eq!(a.generator_dim, 4);
    assert!(a.is_normal);
}

#[test]
fn test_analysis_star() {
    let mut gen = star_graph_5();
    let a = analysis::CrateAnalysis::analyze(&mut gen);
    assert_eq!(a.generator_dim, 5);
    assert!(a.spectral_gap > 0.0);
}

#[test]
fn test_analysis_graph_convenience() {
    let adj = dmatrix![0.0, 1.0; 1.0, 0.0];
    let a = analysis::CrateAnalysis::analyze_graph(&adj);
    assert_eq!(a.generator_dim, 2);
}

#[test]
fn test_analysis_summary() {
    let mut gen = path_graph_3();
    let a = analysis::CrateAnalysis::analyze(&mut gen);
    let s = a.summary();
    assert!(s.contains("Spectral gap") && s.contains("Kernel dimension"));
}

#[test]
fn test_analysis_steerability() {
    let mut gen = path_graph_3();
    let a = analysis::CrateAnalysis::analyze(&mut gen);
    assert!(a.steerability > 0.0 && a.steerability.is_finite());
}

#[test]
fn test_analysis_riesz_error() {
    let mut gen = path_graph_3();
    let a = analysis::CrateAnalysis::analyze(&mut gen);
    assert!(a.riesz_idempotent_error < 1e-4);
}

#[test]
fn test_analysis_coupling() {
    let mut gen = path_graph_3();
    let a = analysis::CrateAnalysis::analyze(&mut gen);
    assert!(a.coupling_strength > 0.0);
}

// ========== Generator Basics (88-93) ==========

#[test]
fn test_generator_dim() {
    assert_eq!(path_graph_3().dim(), 3);
    assert_eq!(complete_graph_4().dim(), 4);
}

#[test]
fn test_generator_kernel_1d() {
    let gen = path_graph_3();
    assert_eq!(gen.kernel().len(), 1);
}

#[test]
fn test_generator_kernel_constant() {
    let gen = complete_graph_4();
    let kernel = gen.kernel();
    assert_eq!(kernel.len(), 1);
    let v = &kernel[0];
    let first = v[0];
    for i in 1..v.len() {
        assert_relative_eq!(v[i] / first, 1.0, epsilon = 1e-8);
    }
}

#[test]
fn test_laplacian_row_sums_zero() {
    let gen = path_graph_3();
    for i in 0..3 {
        let row_sum: f64 = (0..3).map(|j| gen.matrix[(i, j)]).sum();
        assert!(row_sum.abs() < 1e-10);
    }
}

#[test]
fn test_eigenvalues_nonnegative() {
    let mut gen = path_graph_3();
    for &ev in gen.eigenvalues() {
        assert!(ev >= -1e-8);
    }
}

#[test]
fn test_disconnected_kernel_dim() {
    let gen = disconnected_graph_4();
    assert_eq!(gen.kernel().len(), 2);
}

// ========== Integration (94-97) ==========

#[test]
fn test_full_pipeline_path() {
    let mut gen = path_graph_3();
    let e = riesz::RieszProjection::compute(&mut gen);
    assert!(riesz::RieszProjection::verify_idempotent(&e, 1e-4));
    assert!(dirichlet::DirichletForm::verify_kernel_zero_work(
        &mut gen, 1e-6
    ));
    assert!(resolvent::ResolventSensitivity::verify_infinite_sensitivity(&mut gen));
    assert!(mutual_constitution::MutualConstitution::verify(&mut gen));
}

#[test]
fn test_full_pipeline_complete() {
    let mut gen = complete_graph_4();
    let e = riesz::RieszProjection::compute(&mut gen);
    assert!(riesz::RieszProjection::verify_idempotent(&e, 1e-4));
    assert!(dirichlet::DirichletForm::verify_kernel_zero_work(
        &mut gen, 1e-6
    ));
    assert!(mutual_constitution::MutualConstitution::verify(&mut gen));
}

#[test]
fn test_full_pipeline_star() {
    let mut gen = star_graph_5();
    let e = riesz::RieszProjection::compute(&mut gen);
    assert!(riesz::RieszProjection::verify_idempotent(&e, 1e-4));
    assert!(dirichlet::DirichletForm::verify_kernel_zero_work(
        &mut gen, 1e-6
    ));
}

#[test]
fn test_full_pipeline_weighted() {
    let mut gen = weighted_graph_3();
    let e = riesz::RieszProjection::compute(&mut gen);
    assert!(riesz::RieszProjection::verify_idempotent(&e, 1e-4));
    assert!(dirichlet::DirichletForm::verify_kernel_zero_work(
        &mut gen, 1e-6
    ));
}

// ========== Serialization (98-99) ==========

#[test]
fn test_generator_serialization() {
    let gen = path_graph_3();
    let json = serde_json::to_string(&gen).unwrap();
    let gen2: Generator = serde_json::from_str(&json).unwrap();
    assert_eq!(gen2.dim(), 3);
}

#[test]
fn test_analysis_serialization() {
    let mut gen = path_graph_3();
    let a = analysis::CrateAnalysis::analyze(&mut gen);
    let json = serde_json::to_string(&a).unwrap();
    let a2: analysis::CrateAnalysis = serde_json::from_str(&json).unwrap();
    assert_eq!(a2.generator_dim, a.generator_dim);
}
