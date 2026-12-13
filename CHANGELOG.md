# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.8.1]

### Fixed

- **`garch::fit` starts from six points of arch's grid, not one**, and keeps
  the highest likelihood (`garch::STARTS`, `garch::starts`). On a 4h series
  whose likelihood has two optima on the persistence-one boundary, the one
  start reached α 0.16, β 0.84, 0.18 below arch's α 0.066, β 0.934;
  from six it reaches arch's (galata-datawatch `design/measured.md`,
  2026-12-13). The first start is still arch's own, so `starting_values` is
  unchanged. A fit costs up to six searches.
- `examples/fit_file.rs`: fit one series from a file, to look at a case.

## [0.8.0]

### Added

- **The fitted covariance** (`port-fitted-covariance-to-rust`): what
  galata-datawatch's `varcov` computed at its fitted horizons (5m, 1h, 4h)
  through arch and `gr.models.corr`. Held to that Python on seeded synthetic
  fixtures (`testdata/fitted/`, written by galata-research's
  `scripts/write_quant_fitted_fixtures.py`; nothing recorded is in them).
  - `optimise::minimise`: limited-memory BFGS projected onto a box, central
    differences, deterministic.
  - `garch`: the constant-mean GARCH(1,1) and GJR(1,1) under normal or
    standardised Student-t errors. At given parameters it is arch 8.0 term
    for term: the backcast, the variance bounds, the recursion, the
    likelihood, the starting grid, σ and z, the one-step forecasts (also from
    origins after the fit sample), and the robust standard errors. `fit` is
    this crate's own search over (μ, ω, persistence, its shares, ν), so
    persistence below one is a bound.
  - `corr`: CCC's Q̄ and R̄, DCC's path, likelihood and fit, and Σ of the
    next bar from each margin's variance, R and the seasonal factors.
  - `seasonal`: hour-of-day factors fitted over a window, deseasonalised
    returns, and the factor of a target bar's cell.
  - `regime`: Engle and Sheppard's constancy test, Wied and Galeano's
    monitor and its simulated critical value, and FHS VaR and ES.
  - `sum`: numpy's pairwise summation and linear quantile, so a likelihood
    is added in numpy's order.
  - In the Python bindings: `garch_fit`, `garch_filter`, `garch_forecasts`,
    `corr_estimate` and `seasonal_hour_of_day`.

  **What is held and what is checked.** Everything computed at given
  parameters agrees with the oracle within 1e-12 relative. Where the
  likelihood's maximum lies is not held: galata-quant's fit must reach the
  oracle's log-likelihood less 1e-6 × n, and on every fixture it exceeds it
  (by 9e-9 to 4e-7 for the six univariate series, by 4e-3 for DCC).
  Standard errors are finite differences of a sum and are held at 1e-5.
  The monitor's critical value is simulated with this crate's own generator
  (xoshiro256++, Box and Muller), which cannot reproduce numpy's stream; it
  is held to the oracle's within three Monte Carlo standard errors.

## [0.7.0]

### Added

- **The realized-variance forecast** (`port-realvol-to-rust`): what
  galata-datawatch's `realvol` signal computed in Python. Held to that Python
  on seeded synthetic fixtures (`testdata/signals/realized.json` and
  `har.json`, written by galata-research's
  `scripts/write_quant_signal_fixtures.py`; nothing recorded is in them).
  - `realized::bucket`: a bucket's realized variance, its two semivariances
    and its quarticity from the returns inside it, and none of them for a
    bucket that does not hold every return it should.
  - `matrix::least_squares`: the least-squares fit of a design of full column
    rank, by Householder QR with column pivoting. A rank-deficient design is
    refused, never answered with a minimum-norm solution. `matrix::condition`
    and `matrix::condition_scaled` are a design's condition number as it is
    and with each column scaled to unit length.
  - `har`: HAR and HARQ forecasts of realized variance on the walk-forward
    schedule (`walk`): an expanding window refitted at every origin, one
    direct regression per horizon for the h-th bucket and for the sum over
    the h, a row training horizon h only once its whole target has closed,
    and a forecast outside its training targets' range replaced by their
    mean and marked `filtered`. `training_design` is the design a refit
    fits, `trailing_mean` its weekly and monthly columns, `qlike` the loss a
    forecast is judged by. The other variants of galata-research's `har`
    (SHAR, the jump models, weighted least squares, a rolling window, a refit
    every k origins) are not ported: no signal uses them.
  - `galata_quant.har` in the Python bindings: NumPy in, a dict of arrays
    out, with `gr.models.vol.har`'s argument names and the row of the first
    origin where it takes a split instant.

  **How closely a forecast agrees with the Python.** The oracle solves with
  an SVD and this with a pivoted QR. On the fixtures the largest difference
  in a forecast is 5.5e-14 relative. The designs' condition numbers are near
  1e7 as they are, which is mostly units (an intercept of 1 beside an RV near
  1e-4), and near 20 with each column scaled to unit length; a forecast is
  held to 100 times the second times machine precision, no tighter than
  1e-12 and no looser than 1e-8. Realized measures and QLIKE are sums and are
  held to 1e-12.

## [0.6.0]

### Added

- **The signals' arithmetic** (`port-ten-signals-to-rust`): what
  galata-datawatch's ten signal calculators without a fitted model computed
  in Python, as pure functions over slices. Each is held to that Python on
  seeded synthetic fixtures (`testdata/signals/`, written by galata-research's
  `scripts/write_quant_signal_fixtures.py`; nothing recorded is in them), a
  number to 1e-12 relative, a count, a flag and a refusal's words exactly.
  - `robust`: the median and the scaled MAD behind a robust z (none when the
    MAD is zero), the share of a sample below a value, a quantile by nearest
    rank (a rank between two values takes the upper, as polars does), and the
    mean, winsorised mean and two quantiles weighted by how long a value
    stood.
  - `moments::realized`: realized variance, skewness and kurtosis of a
    period's returns; no skewness or kurtosis under a minimum count or with
    no variance.
  - `jumps`: Huang and Tauchen's relative jump and its ratio statistic
    (`ratio`), Boudt, Croux and Laurent's periodicity factor by slot of the
    day (`periodicity`), Lee and Mykland's test by their Gumbel rule
    (`lee_mykland`, `gumbel_threshold`, `window`), and a fixed-parameter
    Hawkes intensity (`intensity`).
  - `leadlag`: the shifted Hayashi–Yoshida correlation over a lag grid
    (`ticks`, `curve`) and its lead, correlation at zero and lead-lag ratio
    (`summary`).
  - `liquidity`: order-flow imbalance by bucket (`ofi`) and the fit of a
    bucket's return on it (`impact`), signed trade flow by bucket (`flow`),
    Amihud's illiquidity over it (`amihud`), and each trade's effective
    spread and later price impact (`effective`).

  Not in the Python bindings: galata-research keeps its own implementations
  of these for now, and they are this crate's oracle.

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
