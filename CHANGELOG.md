# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.1.0]

### Added

- **The library and its bindings** (`add-galata-quant`): `galata-quant`, pure
  Rust, and `galata-quant-py`, the Python module `galata_quant`.
- **Slice 1, the EWMA covariance**: `joint`, `ewma` (Σ, ρ, warm-up, effective
  sample) and `matrix` (beta, absorption, Mahalanobis, surprise, turbulence),
  each held to galata-research's Python on recorded data within 1e-10
  relative.
