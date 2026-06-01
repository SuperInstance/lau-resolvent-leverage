# lau-resolvent-leverage

**Resolvent Leverage Theorem — ‖R(λ)‖ = 1/dist, zero work at the still point, infinite sensitivity, mutual constitution of center and periphery.**

[![Tests](https://img.shields.io/badge/tests-100-passing-brightgreen)]()
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

## What This Does

This crate implements the **Resolvent Leverage Theorem** (also called the Still-Point Identity): for a generator matrix L with isolated kernel and spectral gap γ, the resolvent R(λ) = (λI − L)⁻¹ satisfies ‖R(λ)‖ = 1/dist(λ, σ(L)) for normal operators. The kernel (the "still point") does zero Dirichlet work, has infinite resolvent sensitivity, and is mutually constituted with the periphery.

The library provides:

- **Riesz projection** — spectral projector onto ker(L), verified idempotent (e² = e)
- **Resolvent sensitivity** — ‖R(λ)‖ → ∞ as λ → 0, the still-point identity
- **Dirichlet form** — E(f, f) = ⟨f, Lf⟩ vanishes exactly on ker(L) (zero work)
- **Spectral gap stability** — Davis–Kahan sin(θ) theorem bounds on perturbation
- **Collapse rate** — e^{−tL} → e (the projector) at rate γ
- **Mutual constitution** — center and periphery co-create each other
- **Non-normal analysis** — pseudospectral leverage for non-symmetric operators
- **Slow-mode steering** — eigenvalues closest to 0 are the "leverage points"
- **Gap engineering** — widen or narrow the spectral gap by scaling periphery dynamics
- **Crate analysis** — one-call summary of any generator's resolvent leverage properties

## Key Idea

> The still point does zero work, has infinite sensitivity, and is mutually constituted with the periphery.

Given a generator L (e.g., a graph Laplacian):

1. **Zero work**: The kernel ker(L) does zero Dirichlet work — ⟨f, Lf⟩ = 0 for all f ∈ ker(L).
2. **Infinite sensitivity**: The resolvent norm ‖R(λ)‖ → ∞ as λ → 0 — approaching the still point amplifies everything.
3. **Mutual constitution**: The projector e onto ker(L) is constructed from the periphery (non-kernel eigenvectors), and the periphery's dynamics are governed by the projector. Neither exists without the other.
4. **Collapse**: The semigroup e^{−tL} converges to e at rate γ = spectral gap.

This is the Resolvent Leverage Theorem: the center of the system is a fixed point with zero computational work but infinite leverage over the dynamics.

## Install

```toml
[dependencies]
lau-resolvent-leverage = "0.1"
```

Or:

```sh
cargo add lau-resolvent-leverage
```

### Dependencies

- `nalgebra` — linear algebra (eigenvalues, SVD, matrix exponential, inverses)
- `serde` — serialization
- `num-complex` — complex number support

## Quick Start

```rust
use lau_resolvent_leverage::*;
use nalgebra::dmatrix;

// Create a generator from a graph Laplacian
let adj = dmatrix![0.0, 1.0, 0.0;
                   1.0, 0.0, 1.0;
                   0.0, 1.0, 0.0];
let mut gen = Generator::from_graph_laplacian(&adj);

// Decompose and inspect
let gap = gen.spectral_gap();       // Spectral gap γ
let kernel = gen.kernel();          // ker(L) basis vectors
let eigenvalues = gen.eigenvalues();

// Riesz projection (spectral projector onto ker(L))
let e = RieszProjection::compute(&mut gen);
assert!(RieszProjection::verify_idempotent(&e, 1e-6));   // e² = e

// Dirichlet form: zero work on kernel
assert!(DirichletForm::verify_kernel_zero_work(&mut gen, 1e-6));

// Resolvent sensitivity: ‖R(λ)‖ → ∞ as λ → 0
assert!(ResolventSensitivity::verify_infinite_sensitivity(&mut gen));

// Mutual constitution
assert!(MutualConstitution::verify(&mut gen));

// Full analysis in one call
let analysis = CrateAnalysis::analyze(&mut gen);
println!("{}", analysis.summary());
```

## API Reference

### `Generator`

The central type — a matrix L with decomposition caching.

| Method | Description |
|--------|-------------|
| `new(matrix)` | Create from any square matrix |
| `from_graph_laplacian(adjacency)` | Create L = D − A from adjacency matrix |
| `dim()` | Dimension n |
| `decompose()` | Compute and cache eigendecomposition |
| `eigenvalues()` | Sorted real eigenvalues |
| `spectral_gap()` | Smallest |λ| for λ ≠ 0 |
| `kernel()` | SVD-based kernel basis vectors |
| `image_e()` | Orthogonal projector onto ker(L) via eigendecomposition |

### `RieszProjection`

Spectral projector e = (1/2πi) ∮ R(λ) dλ onto ker(L).

| Method | Description |
|--------|-------------|
| `compute(generator)` | Compute the projector matrix |
| `verify_idempotent(e, tol)` | Verify e² = e |
| `verify_image_is_kernel(gen, e, tol)` | Verify im(e) = ker(L) |
| `verify_kernel_property(gen, e, tol)` | Verify Le = 0 |

### `ResolventSensitivity`

Resolvent norm and the still-point identity ‖R(λ)‖ = 1/dist(λ, σ(L)).

| Method | Description |
|--------|-------------|
| `resolvent_real(gen, λ)` | Compute R(λ) = (λI − L)⁻¹ |
| `resolvent_norm(gen, λ)` | ‖R(λ)‖ (largest singular value) |
| `spectral_distance(gen, λ)` | min |λ − λᵢ| over eigenvalues λᵢ |
| `verify_identity(gen, λ, tol)` | Verify ‖R(λ)‖ ≈ 1/dist |
| `verify_infinite_sensitivity(gen)` | Verify ‖R(λ)‖ → ∞ as λ → 0 |
| `sensitivity_curve(gen, n)` | (λ, ‖R(λ)‖) pairs along the gap |

### `DirichletForm`

Quadratic form E(f, f) = ⟨f, Lf⟩ — zero on kernel, positive on periphery.

| Method | Description |
|--------|-------------|
| `compute(gen, f)` | E(f, f) = ⟨f, Lf⟩ |
| `compute_bilinear(gen, f, g)` | E(f, g) = ⟨f, Lg⟩ |
| `verify_kernel_zero_work(gen, tol)` | All kernel vectors have E = 0 |
| `verify_nonzero_energy(gen, tol)` | Some periphery vector has E > 0 |
| `verify_psd(gen, samples, tol)` | Random sampling positive semi-definiteness |
| `energy_spectrum(gen)` | Eigenvalues = Dirichlet energies |

### `SpectralGap`

Davis–Kahan perturbation bounds.

| Method | Description |
|--------|-------------|
| `davis_kahan_bound(‖δ‖, γ)` | sin(θ) ≤ ‖δ‖ / γ |
| `verify_stability(gen, δ)` | Full stability analysis → `StabilityResult` |
| `batch_verify(gen, scales)` | Multiple perturbation scales |
| `projection_condition(gen)` | 1/γ — condition number of the projection |

#### `StabilityResult`

| Field | Description |
|-------|-------------|
| `perturbation_norm` | ‖δ‖ |
| `projection_perturbation` | ‖ẽ − e‖ |
| `spectral_gap` | γ |
| `davis_kahan_bound` | ‖δ‖ / γ |
| `bound_satisfied` | Projection perturbation ≤ bound |

### `CollapseRate`

Semigroup e^{−tL} → e at rate γ.

| Method | Description |
|--------|-------------|
| `semigroup(gen, t)` | Matrix exponential e^{−tL} (Taylor series) |
| `collapse_distance(gen, t)` | ‖e^{−tL} − e‖ |
| `simulate_collapse(gen, steps)` | Full time evolution → `CollapseResult` |
| `verify_convergence_to_kernel(gen, t_max, tol)` | Does e^{−tL}f → ker(L)? |

#### `CollapseResult`

| Field | Description |
|-------|-------------|
| `times` | Time points |
| `distances` | ‖e^{−tL} − e‖ at each time |
| `observed_rate` | Estimated convergence rate |
| `expected_rate` | γ (spectral gap) |
| `rate_match` | Observed ≈ expected |

### `MutualConstitution`

Center and periphery co-create each other.

| Method | Description |
|--------|-------------|
| `center_from_periphery(gen)` | Verify projector is reconstructed from periphery |
| `verify_periphery_to_center_flow(gen)` | Periphery vectors flow toward center under e^{−tL} |
| `coupling_strength(gen)` | 1/γ — how tightly center/periphery are coupled |
| `verify(gen)` | Both constitution and flow hold |

#### `ConstitutionResult`

| Field | Description |
|-------|-------------|
| `reconstruction_error` | ‖e² − e‖ |
| `flow_rate` | γ |
| `constitution_holds` | Error < tolerance |

### `PseudospectralLeverage`

Non-normal analysis — when L is not symmetric.

| Method | Description |
|--------|-------------|
| `is_normal(gen, tol)` | Check L·Lᵀ = Lᵀ·L |
| `departure_from_normality(gen)` | ‖LᵀL − LLᵀ‖ / ‖L‖² |
| `transient_amplification_bound(gen)` | Upper bound on transient growth |
| `resolvent_norm(gen, λ)` | ‖R(λ)‖ (works for non-normal) |
| `leverage_factor(gen, λ)` | ‖R(λ)‖ / (1/dist) — deviation from still-point identity |

### `SlowModeSteering`

Eigenvalues closest to 0 are the leverage points for steering the system.

| Method | Description |
|--------|-------------|
| `slow_modes(gen, n)` | Sorted (eigenvalue, eigenvector) pairs closest to 0 |
| `steering_leverage(gen)` | Leverage = 1/λ for each slow mode |
| `minimum_evidence(gen, shift)` | γ × shift — minimum spectral evidence for a shift |

#### `SteeringResult`

| Field | Description |
|-------|-------------|
| `gap` | Eigenvalue (distance from 0) |
| `leverage` | 1/gap |
| `rank` | Index in sorted order |

### `GapEngineering`

Actively modify the spectral gap by scaling periphery dynamics.

| Method | Description |
|--------|-------------|
| `widen_gap(gen, factor)` | Scale periphery → larger gap |
| `narrow_gap(gen, factor)` | Shrink gap (1/factor widening) |
| `tradeoff_curve(gen, n)` | (gap, 1/gap) pairs for different factors |
| `verify_stability_tradeoff(gen)` | Widening > narrowing |

#### `GapEngineeringResult`

| Field | Description |
|-------|-------------|
| `original_gap` | γ before engineering |
| `new_gap` | γ after engineering |
| `gap_ratio` | new / original |

### `CrateAnalysis`

One-call summary of all resolvent leverage properties.

| Method | Description |
|--------|-------------|
| `analyze(generator)` | Full analysis from a `Generator` |
| `analyze_graph(adjacency)` | Full analysis from an adjacency matrix |
| `summary()` | Human-readable report |

#### `CrateAnalysis` fields

| Field | Description |
|-------|-------------|
| `generator_dim` | n |
| `spectral_gap` | γ |
| `kernel_dim` | dim(ker(L)) |
| `is_normal` | L·Lᵀ = Lᵀ·L? |
| `departure_from_normality` | ‖LᵀL − LLᵀ‖ / ‖L‖² |
| `stability_margin` | γ |
| `steerability` | 1/γ |
| `coupling_strength` | 1/γ |
| `slow_mode_count` | Modes within 2γ of 0 |
| `riesz_idempotent_error` | ‖e² − e‖ |

## How It Works

```
                        σ(L) (spectrum)
        ───────●──────────────●──────────●──────
               λ₁=0          λ₂=γ       λ₃    ...

               ↑              ↑
               STILL POINT    SPECTRAL GAP
               (ker L)        γ

         ‖R(λ)‖ → ∞     ‖R(λ)‖ ≈ 1/γ
         E(f,f) = 0     E(f,f) > 0
         e·f = f        (I-e)·f = f

         ZERO WORK      ALL THE WORK
         INFINITE       FINITE
         SENSITIVITY    SENSITIVITY
```

1. **Generator** — Any square matrix L, typically a graph Laplacian. Has a kernel (λ = 0 eigenvalue) and a spectral gap γ (smallest nonzero eigenvalue).

2. **Riesz projection** — The spectral projector e onto ker(L). Computed via eigendecomposition: e = Σᵢ vᵢvᵢᵀ for kernel eigenvectors. Satisfies e² = e (idempotent), Le = 0 (kernel property).

3. **Resolvent** — R(λ) = (λI − L)⁻¹. For normal L, ‖R(λ)‖ = 1/dist(λ, σ(L)). As λ → 0, ‖R(λ)‖ → ∞ — the still point has infinite sensitivity.

4. **Dirichlet form** — E(f, f) = ⟨f, Lf⟩. This is zero exactly on ker(L) and positive on the periphery. The still point does zero work.

5. **Spectral gap stability** — Davis–Kahan: ‖ẽ − e‖ ≤ ‖δ‖ / γ. A larger gap means more stable projection.

6. **Collapse** — The semigroup e^{−tL} converges to e at rate γ. All periphery modes decay; only the kernel survives.

7. **Mutual constitution** — The projector e is built from periphery eigenvectors (via SVD), and the periphery's dynamics are governed by e. Removing either destroys both.

8. **Non-normal caveat** — For non-symmetric L, ‖R(λ)‖ can exceed 1/dist (pseudospectral leverage). The departure from normality ‖LᵀL − LLᵀ‖ measures this effect.

9. **Slow modes** — Eigenvalues just above 0 are the "leverage points": 1/λ is large, meaning these modes are easy to steer. The spectral gap γ is the maximum leverage.

10. **Gap engineering** — Scale the periphery part (I − e)L(I − e) to widen or narrow γ. Tradeoff: larger gap = more stability but less steerability (1/γ decreases).

## The Math

### The Still-Point Identity

For a normal operator L with eigenvalues 0 = λ₁ < λ₂ ≤ … ≤ λₙ:

**‖R(λ)‖ = 1 / dist(λ, σ(L))**

This means:
- At λ = 0 (the still point): ‖R(0)‖ → ∞ (infinite sensitivity)
- At λ = γ/2 (half the gap): ‖R(γ/2)‖ = 2/γ (finite leverage)
- At λ → ∞: ‖R(λ)‖ → 0 (no sensitivity)

### Riesz Projection

e = (1/2πi) ∮_Γ R(λ) dλ

where Γ encircles only λ = 0. Properties:
- **Idempotent**: e² = e
- **Self-adjoint**: e = eᵀ (for symmetric L)
- **Range**: im(e) = ker(L)
- **Complement**: (I − e) projects onto the periphery

### Dirichlet Form

E(f, f) = ⟨f, Lf⟩ = Σᵢ λᵢ|⟨vᵢ, f⟩|²

- E(f, f) = 0 ⟺ f ∈ ker(L) (zero work at still point)
- E(f, f) > 0 for f ⊥ ker(L) (positive on periphery)
- E is positive semi-definite for L a Laplacian

### Davis–Kahan Theorem

For perturbation L̃ = L + δ:

**sin θ(ker(L̃), ker(L)) ≤ ‖δ‖ / γ**

where γ is the spectral gap. This bounds how much the projector shifts under perturbation.

### Collapse Rate

e^{−tL} = e + Σᵢ₌₂ⁿ e^{−λᵢt} vᵢvᵢᵀ

As t → ∞:
- All non-kernel modes decay as e^{−λᵢt}
- The slowest decay is e^{−γt} (spectral gap determines rate)
- Limit: lim(t→∞) e^{−tL} = e (the Riesz projection)

### Mutual Constitution

The center (ker(L)) and periphery (im(L)) satisfy:
1. e is constructed from the SVD of L (periphery determines center)
2. e^{−tL} drives periphery toward center (center attracts periphery)
3. Coupling strength = 1/γ (inverse spectral gap)
4. Neither can be removed without destroying the other

### Non-Normal Extension

For non-normal L (LLᵀ ≠ LᵀL):
- ‖R(λ)‖ can exceed 1/dist (Kreiss matrix theorem)
- Transient amplification: ‖e^{−tL}‖ can exceed 1 before decaying
- Pseudospectral leverage = ‖R(λ)‖ / (1/dist) measures the non-normal effect
- Departure from normality = ‖LᵀL − LLᵀ‖ / ‖L‖²

### Gap Engineering

Modify L → L' = L + (α − 1) · (I − e)L(I − e):

- α > 1 widens the gap (stronger periphery dynamics)
- α < 1 narrows the gap (weaker periphery dynamics)
- Tradeoff: gap ↑ ⟹ stability ↑ but steerability ↓

## License

MIT
