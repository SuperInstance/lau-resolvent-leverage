# lau-resolvent-leverage

Resolvent Leverage Theorem (Still-Point Identity) — Opus's corrected and proved version of the spinning top insight.

## Theorem

For a generator L with isolated kernel and spectral gap γ:

1. **Riesz Projection**: The idempotent e = (1/2πi)∮ R(λ)dλ projects onto ker(L)
2. **Zero Work**: The Dirichlet form vanishes on im(e) = ker(L) — E(f,f) = 0 iff f ∈ ker(L)
3. **Infinite Sensitivity**: ‖R(λ)‖ = 1/dist(λ, σ(L)) → ∞ as λ → 0
4. **Stability = Gap**: Davis-Kahan bound ‖ẽ - e‖ ≲ ‖ΔL‖/γ
5. **Collapse Rate**: e^{-tL} → e at rate γ
6. **Mutual Constitution**: Center assembled from periphery (Riesz integral), periphery flows into center

## Extensions

- **Non-normal caveat**: Pseudospectral leverage for irreversible systems
- **Slow-mode steering**: Perturb along smallest-gap modes for maximum belief shift
- **Gap engineering**: Widen γ for stable beliefs, narrow γ for steerable beliefs

## Usage

```rust
use lau_resolvent_leverage::*;
use nalgebra::matrix;

// Create a graph Laplacian
let adj = matrix![0.0, 1.0, 1.0;
                  1.0, 0.0, 1.0;
                  1.0, 1.0, 0.0];
let mut gen = Generator::from_graph_laplacian(&adj);

// Full analysis
let analysis = CrateAnalysis::analyze(&mut gen);
println!("{}", analysis.summary());
```

## License

MIT
