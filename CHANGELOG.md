# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.3.0]

### Added

- **Option pricing** (`add-option-pricing`), `option`:
  - `option::black76` gives Black-76 on the forward given. The value is
    discounted by the discount factor given; the greeks are those of the
    undiscounted price, as Derive states them (delta and gamma on the
    forward, vega per volatility point, theta per calendar day of 365);
  - the zero-variance and zero-strike limits are returned as the formula's
    own limits; an impossible input is refused, naming it;
  - `option::revalue` values option legs at each relative spot shock, with
    the forward scaled and volatility, expiry and discount held. One refused
    leg refuses the grid;
  - it is held to the previous reference implementation's fixtures and
    to recorded public Derive tickers;
  - in Python: `galata_quant.option.black76` and `galata_quant.option.revalue`.
- **`libm` as a direct dependency** (already in the tree through num-traits).
  It is fdlibm's erf and erfc, for the normal CDF.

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
