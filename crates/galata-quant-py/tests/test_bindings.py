"""galata_quant from Python: each binding answers, NumPy in and out, a refusal raised with its reason.

The numbers themselves are held to the oracle in Rust (crates/galata-quant/tests)
and in galata-research's tests; here, that the edge converts faithfully.
"""

import json
import math
from pathlib import Path

import numpy as np
import pytest

import galata_quant as gq

TESTDATA = Path(__file__).resolve().parents[3] / "testdata"


def fixture(name="ewma-1d-eight"):
    return json.loads((TESTDATA / f"{name}.json").read_text())


def joint_of(f):
    i = f["input"]
    names = i["tickers"]
    return gq.joint(
        [names[k] for k in i["ticker"]],
        np.array(i["ts"], dtype=np.int64),
        np.array(i["close_ts"], dtype=np.int64),
        np.array(i["value"], dtype=np.float64),
        np.array(i["missing"], dtype=bool),
    )


def test_the_joint_sample_crosses_the_edge_unchanged():
    f = fixture()
    j = joint_of(f)
    assert j["tickers"] == f["joint"]["tickers"]
    assert j["youngest"] == f["joint"]["youngest"]
    assert j["ts"].tolist() == f["joint"]["ts"]
    assert j["after_gap"].tolist() == f["joint"]["after_gap"]
    assert j["values"].shape == (len(f["joint"]["ts"]), len(j["tickers"]))
    assert j["values"].reshape(-1).tolist() == f["joint"]["values"]


def test_the_ewma_returns_sigma_and_rho_per_row():
    f = fixture()
    j = joint_of(f)
    w, sigma, rho = gq.ewma(j["values"], j["youngest"], lam=0.94)
    assert w == f["ewma"]["warmup"] == 33
    assert sigma.shape == rho.shape == (f["ewma"]["rows"], len(j["tickers"]), len(j["tickers"]))
    last = np.array(f["ewma"]["sigma_last"]).reshape(sigma.shape[1:])
    assert np.allclose(sigma[-1], last, rtol=1e-10, atol=0)
    assert np.allclose(np.diagonal(rho[-1]), 1.0)


def test_a_refusal_is_raised_with_its_reason():
    values = np.zeros((20, 2))
    with pytest.raises(gq.Refused, match=r"holds 20 returns, under warmup=33: it starts at NVDA's first return"):
        gq.ewma(values, "NVDA", lam=0.94)
    assert issubclass(gq.Refused, ValueError)
    with pytest.raises(gq.Refused, match="BTC is not among the instruments"):
        gq.beta(np.eye(2), ["ETH", "SOL"], "BTC")


def test_the_derived_figures_answer():
    f = fixture()
    n = len(f["joint"]["tickers"])
    last = np.array(f["ewma"]["sigma_last"]).reshape(n, n)
    before = np.array(f["ewma"]["sigma_before_last"]).reshape(n, n)
    values = np.array(f["joint"]["values"]).reshape(-1, n)
    betas = gq.beta(last, f["joint"]["tickers"], "BTC")
    assert [b[0] for b in betas] == [b[0] for b in f["derived"]["beta"]]
    assert gq.absorption(last) == pytest.approx(f["derived"]["absorption"], rel=1e-10)
    s = gq.surprise(values[-1], before)
    assert s["chi2_percentile"] == pytest.approx(f["derived"]["surprise"]["chi2_percentile"], rel=1e-10)
    assert gq.turbulence(values)[0] == pytest.approx(f["derived"]["turbulence"][0], rel=1e-10)
    assert gq.mahalanobis(values[-1], before) == pytest.approx(f["derived"]["mahalanobis"], rel=1e-10)


def test_parametric_and_component_var():
    v = np.array([0.02, 0.03, 0.01])
    rho = np.array([[1, 0.8, 0.2], [0.8, 1, 0.1], [0.2, 0.1, 1]])
    sigma = rho * np.outer(v, v)
    w = [10_000.0, 5_000.0, -3_000.0]
    var = gq.parametric_var(sigma, w)
    assert var == pytest.approx(764.869784994135, rel=1e-10)
    assert sum(c for _, c in gq.component_var(sigma, w)) == pytest.approx(var, rel=1e-9)


def test_the_effective_sample_and_warm_up():
    assert gq.ewma_warmup(0.94) == 33
    assert gq.ewma_n_eff(0.94) == pytest.approx(1.94 / 0.06)
    assert math.isclose(gq.ewma_n_eff(0.0, 10.0), 1.0)
