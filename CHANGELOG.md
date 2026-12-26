# Changelog

## 0.2.0

### Fixed
- Non-symmetric matrices were decomposed as if symmetric.
- e^(-tL) was wrong for stiff matrices (no scaling and squaring).
- The perturbation check compared against the wrong projector.
- `verify_psd` only sampled positive vectors.
- Several checks passed on NaN or empty input.
- `resolvent_real` returned (L - λI)^-1 instead of (λI - L)^-1.

### Changed
- What cannot be computed is NaN, `None`, empty or a failed check.
- `spectral_gap` is the smallest modulus of a non-zero eigenvalue; `decay_rate` is new.
- `slow_modes` supports symmetric matrices only.
- `StabilityResult` uses operator norms and the bound ‖δ‖/(γ - ‖δ‖).
- `rate_match` needs agreement within 25 per cent.

### Removed
- `transient_amplification_bound` was not a bound.
