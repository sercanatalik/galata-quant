# galata-quant

**Galata's proven calculations, as pure Rust: the one implementation that
production runs and research calls.**

A calculation is proven in
[galata-research](https://github.com/sercanatalik/galata-research) first:
studied, preregistered where it is a claim, tested. It then moves here, with
the Python it replaces kept as its oracle. From then on there is one
implementation of it:

```
  galata-quant (this repo)
    crates/galata-quant      pure: slices and matrices in, numbers out
    crates/galata-quant-py   PyO3 bindings, module `galata_quant`
         ^                          ^
         | Rust                     | Python
  galata-datawatch               galata-research
  (the signals calculators)      (gr.models.corr.ewma and friends call it)
```

## What "pure" means here

A function reads and writes no file, no network, no clock and no environment,
and knows nothing of Python. The same arguments give the same result on every
machine it builds on; CI checks that on Linux and macOS.

A figure the inputs cannot support is a `Refused` naming why: too few joint
returns for the warm-up, a reference instrument that is absent, a covariance
that is not positive definite. It is never a number, and never a fallback to
another method.

## What is here

Slice 1, the covariance that needs no optimiser (`add-galata-quant`):

| module | what | ported from |
|---|---|---|
| `joint` | the rows where every instrument has a return; `after_gap`; the instrument that starts the sample | galata-research `models.corr.joint` |
| `ewma` | RiskMetrics' Σ and ρ, λ = 0.94 by default, warm-up ⌈(1+λ)/(1−λ)⌉; the effective sample | galata-research `models.corr.ewma` |
| `var` | parametric VaR at a confidence; each exposure's marginal and component VaR, summing to VaR; each group's (a strategy's) VaR alone and share, the shares summing to VaR (`add-strategy-risk`) | galata-desk `risk/var.rs` |
| `option` | Black-76 on a forward: value discounted, greeks of the undiscounted price in Derive's units (vega per point, theta per day); `revalue`, a book across spot shocks with strike volatility held (`add-option-pricing`) | the previous reference implementation of Black-76 |
| `matrix` | beta to a reference, absorption ratio, surprise (Mahalanobis, χ² percentile, magnitude, correlation), turbulence | galata-datawatch `py/signals/matrix.py` |
| `valuation` | a book's exposure by factor and leg (spot, perpetual, options' delta) with its net and the gross before netting, a holding with no price named; greeks in USD; the options' 1-day gamma loss at 99% and vega loss; an expiry's discount implied by its options' marks (`consolidate-valuation`) | galata-datawatch's galata-risk |
| `realized` | a bucket's realized variance, semivariances and quarticity from its returns; nothing for a bucket short of a return (`port-realvol-to-rust`) | galata-research `timeseries.realized_from` |
| `har` | HAR and HARQ forecasts of realized variance, walk-forward, with the insanity filter; QLIKE; fitted by `matrix::least_squares` (pivoted QR, a rank-deficient design refused) | galata-research `models.vol.har` |

Later slices: fitted volatility (GARCH-t, GJR-t) and correlation (CCC, DCC),
VaR and its backtests.

## Equivalence

`option` is held to two oracles in `testdata/option/`. The first is the
previous reference implementation of Black-76: its price and its AD greeks over a grid of both rights,
moneyness, expiry, volatility and discount. The second is the venue: public
Derive tickers, repriced to Derive's own mark and greeks. That second check
pins conventions within the venue's printed precision, not arithmetic.

`valuation` is held to galata-risk as it computed before the move:
`testdata/valuation/` was written by galata-risk's own test on a synthetic
book (every kind of holding it values, one with no price and one option with
no greeks), and each figure is held within 1e-12 relative.

`testdata/` holds the oracle's results on a slice of the recorded tape, with a
manifest naming the range and the research commit that wrote them. The Rust
tests hold the crate to them within each function's stated tolerance (1e-10
relative for slice 1), and galata-research's tests hold the bindings to the
same Python.

## Building

```sh
cargo test --workspace
uvx maturin build --release -m crates/galata-quant-py/Cargo.toml
```

galata-research depends on the bindings by git tag; uv builds them with
maturin, so a research machine needs a Rust toolchain.

## Licence

MIT.
