# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.2.0]

### Added

- **Parametric VaR and its components** (`add-risk-controls`): `var::z`,
  `var::parametric` (z·√(wᵀΣw)) and `var::components` (each exposure's
  marginal and component VaR, which sum to VaR), as galata-desk's
  `risk/var.rs` computed them, held to an independent numpy oracle
  (`tests/var_oracle.py`). A singular Σ is a figure; a Σ whose quadratic form
  is negative or not finite is refused. In Python: `parametric_var`,
  `component_var`.

## [0.1.0]

### Added

- **The library and its bindings** (`add-galata-quant`): `galata-quant`, pure
  Rust, and `galata-quant-py`, the Python module `galata_quant`.
- **Slice 1, the EWMA covariance**: `joint`, `ewma` (Σ, ρ, warm-up, effective
  sample) and `matrix` (beta, absorption, Mahalanobis, surprise, turbulence),
  each held to galata-research's Python on recorded data within 1e-10
  relative.
