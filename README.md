# lau-resolvent-leverage

**Dense-matrix spectral calculations on small generator matrices: the identity ‖R(λ)‖ = 1/dist holds for normal matrices only, and "still point" and "mutual constitution" are names for linear algebra, not new results.**

**Resolvent Leverage Theorem — ‖R(λ)‖ = 1/dist, zero work at the still point.**

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

## What This Does

This crate implements the **Resolvent Leverage Theorem** (also called the Still-Point Identity): for a generator matrix L with isolated kernel and spectral gap γ, the resolvent R(λ) = (λI − L)⁻¹ satisfies ‖R(λ)‖ = 1/dist(λ, σ(L)) for normal operators. The kernel is called the "still point" and the rest the "periphery".

The library provides:

- **Riesz projection** — spectral projector onto ker(L) along im(L)
- **Resolvent sensitivity** — ‖R(λ)‖ → ∞ as λ → 0, the still-point identity
- **Dirichlet form** — E(f, f) = ⟨f, Lf⟩ vanishes exactly on ker(L) (zero work)
- **Spectral gap stability** — Davis–Kahan sin(θ) bound for symmetric L and symmetric perturbations
- **Collapse rate** — e^{−tL} → e (the projector) at rate γ
- **Mutual constitution** — checks that the projector exists and the rest decays
- **Non-normal analysis** — resolvent growth for non-normal matrices
- **Slow-mode steering** — eigenvalues closest to 0 are the "leverage points"
- **Gap engineering** — widen or narrow the spectral gap by scaling periphery dynamics
- **Crate analysis** — one-call summary of any generator's resolvent leverage properties

## Key Idea

> At the still point the resolvent blows up: kernel vectors do no work, and everything else decays toward them.

Given a generator L (e.g., a graph Laplacian):

1. **Zero work**: The kernel ker(L) does zero Dirichlet work — ⟨f, Lf⟩ = 0 for all f ∈ ker(L).
2. **Infinite sensitivity**: The resolvent norm ‖R(λ)‖ → ∞ as λ → 0 — approaching the still point amplifies everything.
3. **Projector**: e onto ker(L) is computed from the null spaces of L and Lᵀ; it exists when the zero eigenvalue has no Jordan block.
4. **Collapse**: If every non-zero eigenvalue has positive real part, e^{−tL} converges to e at the smallest such real part (γ for a symmetric Laplacian).

What cannot be computed comes back as NaN or `None`, and `verify_` functions then answer no.

## Install

```toml
[dependencies]
lau-resolvent-leverage = "0.2"
```

Or:

```sh
cargo add lau-resolvent-leverage
```

See crates.io for the published versions.

### Dependencies

- `nalgebra` — linear algebra (eigenvalues, SVD, matrix exponential, inverses)
- `serde` — serialization
- `num-complex` — declared, not used directly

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
| `eigenvalues()` | Real parts of the eigenvalues, sorted |
| `spectral_gap()` | Smallest modulus of a non-zero eigenvalue; NaN if not known |
| `decay_rate()` | Smallest real part of a non-zero eigenvalue |
| `kernel()` | SVD-based kernel basis vectors |
| `image_e()` | Projector onto ker(L) along im(L); NaN if none |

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
| `verify_identity(gen, λ, tol)` | Is ‖R(λ)‖ = 1/dist? (normal matrices) |
| `verify_infinite_sensitivity(gen)` | Verify ‖R(λ)‖ → ∞ as λ → 0 |
| `sensitivity_curve(gen, n)` | (λ, ‖R(λ)‖) pairs along the gap |

### `DirichletForm`

Quadratic form E(f, f) = ⟨f, Lf⟩ — zero on kernel, positive on periphery.

| Method | Description |
|--------|-------------|
| `compute(gen, f)` | E(f, f) = ⟨f, Lf⟩ |
| `compute_bilinear(gen, f, g)` | E(f, g) = ⟨f, Lg⟩ |
| `verify_kernel_zero_work(gen, tol)` | All kernel vectors have E = 0 |
| `verify_nonzero_energy(gen, tol)` | Five sample periphery vectors have E ≠ 0 |
| `verify_psd(gen, samples, tol)` | Positive semi-definite, from the symmetric part (`samples` unused) |
| `energy_spectrum(gen)` | Eigenvalues of (L + Lᵀ)/2 |

### `SpectralGap`

Davis–Kahan perturbation bounds.

| Method | Description |
|--------|-------------|
| `davis_kahan_bound(‖δ‖, γ)` | First-order estimate ‖δ‖ / γ |
| `verify_stability(gen, δ)` | Full stability analysis → `StabilityResult` |
| `batch_verify(gen, scales)` | Multiple perturbation scales |
| `projection_condition(gen)` | 1/γ — condition number of the projection |

#### `StabilityResult`

| Field | Description |
|-------|-------------|
| `perturbation_norm` | ‖δ‖ |
| `projection_perturbation` | ‖ẽ − e‖ |
| `spectral_gap` | γ |
| `davis_kahan_bound` | ‖δ‖ / (γ − ‖δ‖) |
| `bound_satisfied` | ‖δ‖ < γ/2 and the projector moved no more than the bound |

### `CollapseRate`

Semigroup e^{−tL} → e at rate γ.

| Method | Description |
|--------|-------------|
| `semigroup(gen, t)` | Matrix exponential e^{−tL} (scaling and squaring) |
| `collapse_distance(gen, t)` | ‖e^{−tL} − e‖ |
| `simulate_collapse(gen, steps)` | Full time evolution → `CollapseResult` |
| `verify_convergence_to_kernel(gen, t_max, tol)` | Does e^{−tL}f → ker(L)? |

#### `CollapseResult`

| Field | Description |
|-------|-------------|
| `times` | Time points |
| `distances` | ‖e^{−tL} − e‖ at each time |
| `observed_rate` | Estimated convergence rate |
| `expected_rate` | Smallest real part of a non-zero eigenvalue |
| `rate_match` | Observed within 25% of expected |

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
| `resolvent_norm(gen, λ)` | ‖R(λ)‖ (works for non-normal) |
| `leverage_factor(gen, λ)` | ‖R(λ)‖ / (1/dist) — deviation from still-point identity |

### `SlowModeSteering`

Eigenvalues closest to 0 are the leverage points for steering the system.

| Method | Description |
|--------|-------------|
| `slow_modes(gen, n)` | Smallest non-zero |λ| with eigenvectors (symmetric L only) |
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
| `widen_gap(gen, factor)` | Scale the periphery by `factor` |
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
| `stability_margin` | Smallest real part of a non-zero eigenvalue |
| `steerability` | 1/γ |
| `coupling_strength` | 1/γ |
| `slow_mode_count` | Modes within 2γ of 0 |
| `riesz_idempotent_error` | ‖e² − e‖ |

## How It Works

```text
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

2. **Riesz projection** — The spectral projector e onto ker(L). Computed as V(WᵀV)⁻¹Wᵀ from null spaces V of L and W of Lᵀ. Satisfies e² = e (idempotent), Le = 0 (kernel property).

3. **Resolvent** — R(λ) = (λI − L)⁻¹. For normal L, ‖R(λ)‖ = 1/dist(λ, σ(L)). As λ → 0, ‖R(λ)‖ → ∞ — the still point has infinite sensitivity.

4. **Dirichlet form** — E(f, f) = ⟨f, Lf⟩. This is zero exactly on ker(L) and positive on the periphery. The still point does zero work.

5. **Spectral gap stability** — Davis–Kahan, symmetric case with ‖δ‖ < γ/2: the projector of the eigenvalues nearest 0 moves at most ‖δ‖ / (γ − ‖δ‖).

6. **Collapse** — The semigroup e^{−tL} converges to e at rate γ. All periphery modes decay; only the kernel survives.

7. **Mutual constitution** — A name for two checks: e² = e with a non-empty kernel, and decay of the rest toward it.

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

**‖ẽ − e‖ ≤ ‖δ‖ / (γ − ‖δ‖)** for ‖δ‖ < γ/2

where γ is the spectral gap. This bounds how much the projector shifts under perturbation.

### Collapse Rate

e^{−tL} = e + Σᵢ₌₂ⁿ e^{−λᵢt} vᵢvᵢᵀ

As t → ∞:
- All non-kernel modes decay as e^{−λᵢt}
- The slowest decay is e^{−γt} (spectral gap determines rate)
- Limit: lim(t→∞) e^{−tL} = e (the Riesz projection)

### Mutual Constitution

e is computed from L, and e^{−tL} carries everything else toward ker(L). The coupling strength is defined as 1/γ.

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

## Version history

See [CHANGELOG.md](CHANGELOG.md).

## License

MIT
