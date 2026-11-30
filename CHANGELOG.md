# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.5.0]

### Added

- **Grouped VaR** (`add-strategy-risk`), `var::grouped`: for groups of
  exposures that sum to a book (each strategy's, say), each group's VaR as if
  it were the whole book, z·√(gᵀΣg), and its share of the book's VaR,
  z·(gᵀΣw)/√(wᵀΣw), negative when it hedges. The shares sum to the book's VaR;
  a one-factor group's share is that factor's `components` figure. Refused
  where `parametric` is. In Python: `galata_quant.grouped_var`.

## [0.4.0]

### Added

- **Valuation** (`consolidate-valuation`), `valuation`, moved from
  galata-datawatch's galata-risk so that galata-risk and galata-markets value
  a book with one implementation:
  - `valuation::exposure` folds named holdings (factor, leg, signed units) at
    each factor's price into exposure by factor and leg, its net in the
    holdings' order, and the gross before netting; a holding whose factor has
    no price is named, and no gross is stated while one is;
  - `valuation::usd_greeks` states delta in USD, gamma per 1%, vega per point
    and theta per day from the venue's greeks per contract;
  - `valuation::gamma_loss_99` and `valuation::vega_loss`, the options'
    stress losses;
  - `valuation::implied_discount`, an expiry's discount from its options'
    marks: the median of mark over value above a floor, 1 with none;
  - held to galata-risk's results before the move (`testdata/valuation/`);
  - in Python: `galata_quant.valuation`, refusing a non-finite input.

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
