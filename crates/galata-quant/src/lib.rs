//! **galata-quant: Galata's proven calculations, as pure functions.**
//!
//! A function here computes only from its arguments: it reads and writes no
//! file, no network, no clock and no environment, and knows nothing of
//! Python. The same arguments give the same result on every machine the crate
//! builds on (`quant-library`).
//!
//! Each function was proven in galata-research first, and is ported here with
//! that Python kept as its oracle: `testdata/` holds the oracle's results on
//! recorded data, and the tests hold this crate to them within the tolerance
//! each function states (`add-galata-quant`, design D4). galata-research calls
//! these through `galata-quant-py`; galata-datawatch's calculators link them.
//!
//! A figure the inputs cannot support is a [`Refused`] naming why, never a
//! number and never a fallback to another method.
//!
//! Slice 1, the covariance that needs no optimiser:
//!
//! - [`joint`]: the rows at which every instrument has a return;
//! - [`ewma`]: RiskMetrics' Σ and ρ over that sample, and its effective size;
//! - [`matrix`]: what is read from a Σ — beta, absorption, surprise,
//!   turbulence;
//! - [`var`]: parametric VaR, and each exposure's marginal and component
//!   share of it (0.2.0, `add-risk-controls`), and each group of exposures'
//!   VaR alone and share of it (0.5.0, `add-strategy-risk`);
//! - [`option`]: Black-76 on a forward, its greeks in Derive's units, and a
//!   book revalued across spot shocks (0.3.0, `add-option-pricing`);
//! - [`valuation`]: a book's exposure by factor and leg with its gross, greeks
//!   in USD, the options' stress losses and an expiry's implied discount,
//!   moved from galata-risk (0.4.0, `consolidate-valuation`).
//!
//! The signals' arithmetic (0.6.0, `port-ten-signals-to-rust`), each held to
//! the Python it replaces on seeded synthetic fixtures (`testdata/signals/`):
//!
//! - [`robust`]: the median and MAD behind a robust z, a quantile by nearest
//!   rank, and means and quantiles weighted by how long a value stood;
//! - [`moments`]: realized variance, skewness and kurtosis;
//! - [`jumps`]: the bipower jump share and its statistic, Lee and Mykland's
//!   test and the periodicity factor it divides by;
//! - [`leadlag`]: the shifted Hayashi–Yoshida correlation and its summary;
//! - [`liquidity`]: order-flow imbalance and its fit, trade flow, effective
//!   spread and impact, Amihud.
//!
//! The realized-variance forecast (0.7.0, `port-realvol-to-rust`), held to its
//! Python on seeded synthetic fixtures (`testdata/signals/`):
//!
//! - [`realized`]: a bucket's realized variance, semivariances and
//!   quarticity, for a bucket that holds every return it should;
//! - [`har`]: HAR and HARQ forecasts on the walk-forward schedule, with the
//!   insanity filter, and QLIKE; `matrix::least_squares` is what fits them.
//!
//! The fitted covariance (0.8.0, `port-fitted-covariance-to-rust`), held to
//! arch and galata-research at given parameters on seeded synthetic fixtures
//! (`testdata/fitted/`), its fits checked to reach theirs:
//!
//! - [`optimise`]: bounded limited-memory BFGS;
//! - [`garch`]: GARCH and GJR under normal or Student-t errors;
//! - [`corr`]: CCC and DCC, and Σ of the next bar;
//! - [`seasonal`]: hour-of-day factors;
//! - [`regime`]: the constancy test, the sequential monitor, FHS VaR and ES;
//! - [`sum`]: numpy's order of addition.

pub mod corr;
pub mod ewma;
pub mod garch;
pub mod har;
pub mod joint;
pub mod jumps;
pub mod leadlag;
pub mod liquidity;
pub mod matrix;
pub mod moments;
pub mod optimise;
pub mod option;
pub mod realized;
mod refused;
pub mod regime;
pub mod robust;
pub mod seasonal;
pub mod sum;
pub mod valuation;
pub mod var;

pub use refused::Refused;
