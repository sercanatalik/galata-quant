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


# The option module (add-option-pricing, task 5.1). The crate's own f64s for
# the spec's at-the-money call, printed with `{:?}` (shortest round-trip).
ATM_CALL = {
    "value": 137.0788143650708,
    "delta": 0.5342697035912677,
    "gamma": 0.0011553360636194262,
    "vega": 2.279019084399964,
    "theta": -2.279019084399964,
}


def test_an_option_crosses_the_edge_bit_for_bit():
    from galata_quant.option import black76

    got = black76("call", 2000.0, 2000.0, 30 / 365, 0.6)
    assert got == ATM_CALL
    assert gq.option.black76("C", 2000.0, 2000.0, 30 / 365, 0.6, 1.0) == ATM_CALL


def test_an_option_refusal_carries_the_crates_reason():
    with pytest.raises(gq.Refused, match=r"^expiry=-0.001 must be zero or more"):
        gq.option.black76("call", 2000.0, 2000.0, -0.001, 0.6)
    with pytest.raises(gq.Refused, match="right"):
        gq.option.black76("straddle", 2000.0, 2000.0, 0.1, 0.6)


def test_a_revaluation_crosses_the_edge():
    legs = dict(
        amount=[-10.0, -10.0],
        right=["call", "put"],
        strike=[2000.0, 2000.0],
        expiry=[7 / 365, 7 / 365],
        vol=[0.6, 0.6],
        forward=[2000.0, 2000.0],
        discount=[1.0, 1.0],
    )
    grid = gq.option.revalue(**legs, shocks=[-0.1, 0.0, 0.1])
    assert grid["shock"] == [-0.1, 0.0, 0.1]
    call = gq.option.black76("call", 2000.0, 2000.0, 7 / 365, 0.6)["value"]
    put = gq.option.black76("put", 2000.0, 2000.0, 7 / 365, 0.6)["value"]
    assert grid["value"][1] == -10.0 * call + -10.0 * put
    assert len(grid["legs"]["delta"]) == 3 and len(grid["legs"]["delta"][0]) == 2
    assert grid["gamma"][1] < min(grid["gamma"][0], grid["gamma"][2])


def test_a_revaluation_with_a_bad_leg_is_refused_whole():
    with pytest.raises(gq.Refused, match=r"^leg 1: vol=NaN is not finite"):
        gq.option.revalue(
            [1.0, 1.0], ["call", "put"], [2000.0, 2000.0], [0.1, 0.1],
            [0.6, math.nan], [2000.0, 2000.0], [1.0, 1.0], [0.0],
        )


# ---- galata_quant.valuation (0.4.0, consolidate-valuation) ----------------

from galata_quant import valuation as gv  # noqa: E402


def valuation_fixture(name):
    return json.loads((TESTDATA / "valuation" / f"{name}.json").read_text())


def test_the_recorded_book_folds_to_the_crates_figures():
    f = valuation_fixture("exposure")
    held = f["held"]
    e = gv.exposure(
        [h["what"] for h in held],
        [h["factor"] for h in held],
        [h["leg"] for h in held],
        [h["units"] for h in held],
        f["prices"],
    )
    assert set(e["by_factor"]) == set(f["exposures"])
    for factor, net in f["exposures"].items():
        assert math.isclose(e["by_factor"][factor]["net"], net, rel_tol=1e-12)
    assert e["gross"] is None
    assert [u["why"] for u in e["unvalued"]] == ["no price for its factor PURR"]


def test_greeks_losses_and_discounts_from_python():
    g = gv.usd_greeks(-2.0, 2000.0, delta=0.4, gamma=0.0005, vega=3.0, theta=-1.5)
    assert math.isclose(g["delta"], -1600.0) and math.isclose(g["gamma_1pct"], -40.0)
    assert gv.usd_greeks(1.0, 2000.0)["delta"] is None
    assert gv.gamma_loss_99(0.001, 0.03, 90000.0) == 0.0
    assert gv.vega_loss(-120.0, 5.0) == 600.0
    d = valuation_fixture("discount")
    for expiry in d["expiries"]:
        o = expiry["options"]
        got = gv.implied_discount(
            [x["mark"] for x in o], [x["value"] for x in o], [x["forward"] for x in o], d["floor"]
        )
        assert math.isclose(got, expiry["discount"], rel_tol=1e-12)


def test_a_valuation_input_that_cannot_be_used_is_refused():
    with pytest.raises(gq.Refused, match="units\\[0\\] is not finite"):
        gv.exposure(["x"], ["BTC"], ["perp"], [float("nan")], {"BTC": 1.0})
    with pytest.raises(gq.Refused, match="leg\\[0\\]"):
        gv.exposure(["x"], ["BTC"], ["future"], [1.0], {"BTC": 1.0})
    with pytest.raises(gq.Refused, match="factor has 2 rows and units 1"):
        gv.exposure(["x"], ["BTC", "ETH"], ["perp"], [1.0], {})


def test_grouped_var_shares_sum_to_the_books():
    sigma = np.array([[0.0004, 0.0001], [0.0001, 0.0009]])
    parts = [[60000.0, -1000.0], [-20000.0, 5000.0]]
    total = [sum(p[i] for p in parts) for i in range(2)]
    var = gq.parametric_var(sigma, total)
    grouped = gq.grouped_var(sigma, total, parts)
    assert sum(share for _, share in grouped) == pytest.approx(var, rel=1e-9)
    assert all(alone >= 0 for alone, _ in grouped)
    with pytest.raises(gq.Refused):
        gq.grouped_var(sigma, total, [[1.0]])


def har_cases():
    return json.loads((TESTDATA / "signals" / "har.json").read_text())["cases"]


def test_har_from_python_is_what_galata_research_forecast():
    """One synthetic series: the fixture holds gr.models.vol.har's answer for it (galata-research at the manifest's commit)."""
    case = next(c for c in har_cases() if c["name"] == "harq at the minimum")
    out = gq.har(np.array(case["rv"]), np.array(case["rq"]), model="harq", first=case["first"], horizons=case["horizons"], min_obs=case["min_obs"])
    theirs = case["ok"]
    assert out["origin"].tolist() == [r["origin"] for r in theirs]
    assert out["h"].tolist() == [r["h"] for r in theirs]
    assert out["filtered"].tolist() == [r["filtered"] for r in theirs]
    # Loose here: the number is held to its tolerance in Rust (tests/realvol_equivalence.rs).
    np.testing.assert_allclose(out["variance"], [r["variance"] for r in theirs], rtol=1e-8)
    np.testing.assert_allclose(out["cum_variance"], [r["cum_variance"] for r in theirs], rtol=1e-8)


def test_har_needs_no_quarticity_and_says_when_a_forecast_was_replaced():
    case = next(c for c in har_cases() if c["name"] == "har filtered")
    out = gq.har(np.array(case["rv"]), first=case["first"], min_obs=case["min_obs"])
    assert out["filtered"].tolist() == [True] and out["h"].tolist() == [1]
    assert out["variance"][0] > 0


def test_a_har_refusal_carries_the_crates_reason():
    case = next(c for c in har_cases() if c["name"] == "one row short")
    with pytest.raises(gq.Refused, match="the first refit trains on 99 buckets, under min_obs=100"):
        gq.har(np.array(case["rv"]), np.array(case["rq"]), model="harq", first=case["first"], horizons=case["horizons"], min_obs=case["min_obs"])
    with pytest.raises(gq.Refused, match="model='shar' is not one of har, harq"):
        gq.har(np.array(case["rv"]), model="shar", first=150)


def fitted(name):
    return json.loads((TESTDATA / "fitted" / f"{name}.json").read_text())


def test_a_garch_fit_from_python_reaches_archs_likelihood():
    """The fixture holds arch's fit; galata-quant's must reach its likelihood (held at 1e-12 at given parameters in Rust)."""
    case = next(c for c in fitted("univariate")["cases"] if c["name"] == "gjr-t")
    out = gq.garch_fit(np.array(case["y"]), model="gjr", dist="t")
    assert out["names"] == case["names"]
    assert out["loglik"] >= case["loglik"] - 1e-6 * len(case["y"])
    assert len(out["params"]) == len(out["std_err"]) == 6
    assert out["sigma"].shape == out["z"].shape == (len(case["y"]),)
    at = gq.garch_filter(np.array(case["y"]), case["params"], model="gjr", dist="t")
    assert at["loglik"] == pytest.approx(case["loglik"], rel=1e-12)
    assert at["forecast"] == pytest.approx(case["forecast"], rel=1e-12)


def test_forecasts_after_a_fit_cross_the_edge():
    w = fitted("univariate")["walks"][0]
    out = gq.garch_forecasts(np.array(w["y"]), w["params"], w["fit_len"], model=w["model"], dist=w["dist"])
    np.testing.assert_allclose(out, w["forecasts"], rtol=1e-12)


def test_a_model_the_crate_does_not_fit_is_refused_by_name():
    with pytest.raises(gq.Refused, match="model=\"egarch\" is not one galata-quant fits"):
        gq.garch_fit(np.zeros(600), model="egarch")
    with pytest.raises(gq.Refused, match="under min_obs=500"):
        gq.garch_fit(np.full(120, 0.1))


def test_the_correlation_step_from_python():
    f = fitted("correlation")
    z = np.array(f["z"])
    ccc = gq.corr_estimate(z, corr="ccc")
    np.testing.assert_allclose(ccc["qbar"], f["ccc"]["qbar"], rtol=1e-12)
    assert ccc["a"] == 0.0 and ccc["b"] == 0.0
    dcc = gq.corr_estimate(z, corr="dcc")
    assert dcc["loglik"] >= f["dcc_fit"]["loglik"] - 1e-6 * len(z)
    assert 0 <= dcc["a"] and 0 <= dcc["b"] and dcc["a"] + dcc["b"] < 1


def test_seasonal_factors_from_python():
    f = fitted("seasonal")
    rows = f["returns"]
    out = gq.seasonal_hour_of_day(
        [r["ticker"] for r in rows],
        np.array([r["ts"] for r in rows], dtype=np.int64),
        np.array([r["close_ts"] for r in rows], dtype=np.int64),
        np.array([r["return"] for r in rows]),
        min(r["ts"] for r in rows),
        f["fit_end"],
    )
    theirs = {(c["ticker"], c["weekday"], c["hour"]): c["factor"] for c in f["factors"]}
    ours = {(t, w, h): v for t, w, h, v in zip(out["ticker"], out["weekday"], out["hour"], out["factor"])}
    assert ours.keys() == theirs.keys()
    np.testing.assert_allclose([ours[k] for k in theirs], list(theirs.values()), rtol=1e-12)
