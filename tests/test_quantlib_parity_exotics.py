"""Independent comparison with QuantLib: delta conventions, barriers, touches, Vanna-Volga.

Skipped when QuantLib is not installed (``pip install -e ".[validation]"``).

Where the two libraries differ beyond rounding, the reason is on QuantLib's side and
is stated next to the tolerance:

* ``InverseCumulativeNormal`` (Acklam's approximation) is accurate to about 3e-9, so
  QuantLib's closed-form strikes from deltas carry a relative error of about 1e-9;
  ours reproduce their delta to 1e-14 (``test_delta.py``).
* ``blackFormulaImpliedStdDev`` stops at an accuracy of 1e-6 in standard deviation,
  which limits QuantLib's Vanna-Volga vanilla to about 1e-6 in price.
* ``VannaVolgaBarrierEngine`` bumps the volatility by one basis point with one-sided
  differences. We use exact derivatives; the comparison of the method itself swaps
  QuantLib's bumps in (``_quantlib_bumps``) and is then limited by the rounding noise
  those bumps amplify.
"""

import itertools
import math

import pytest

ql = pytest.importorskip("QuantLib")

from fx_pricing import (  # noqa: E402
    Greeks,
    VannaVolgaPillars,
    atm_strike,
    barrier_price,
    delta_from_strike,
    no_touch_price,
    one_touch_price,
    strike_from_delta,
    touch_greeks,
    vanilla_price,
    vanna_volga_barrier_price,
    vanna_volga_vol,
)
from fx_pricing import vanna_volga as vv_module  # noqa: E402

TODAY = ql.Date(2, 1, 2025)
A365 = ql.Actual365Fixed()
SPOT = 1.0850
QL_DELTA = {"spot": ql.DeltaVolQuote.Spot, "forward": ql.DeltaVolQuote.Fwd,
            "spot_pa": ql.DeltaVolQuote.PaSpot, "forward_pa": ql.DeltaVolQuote.PaFwd}
QL_BARRIER = {"down_in": ql.Barrier.DownIn, "down_out": ql.Barrier.DownOut,
              "up_in": ql.Barrier.UpIn, "up_out": ql.Barrier.UpOut}


@pytest.fixture(autouse=True)
def _evaluation_date():
    ql.Settings.instance().evaluationDate = TODAY


def _process(rd, rf, vol):
    return ql.BlackScholesMertonProcess(
        ql.QuoteHandle(ql.SimpleQuote(SPOT)),
        ql.YieldTermStructureHandle(ql.FlatForward(TODAY, rf, A365)),
        ql.YieldTermStructureHandle(ql.FlatForward(TODAY, rd, A365)),
        ql.BlackVolTermStructureHandle(ql.BlackConstantVol(TODAY, ql.NullCalendar(), vol, A365)))


# --------------------------------------------------------------------------- deltas

DELTA_GRID = list(itertools.product((0.96, 1.01), (0.97, 1.02), (0.05, 0.10, 0.30),
                                    (0.02, 0.5, 1.0, 5.0)))


@pytest.mark.parametrize("dd,fd,vol,tau", DELTA_GRID)
def test_deltas_strikes_and_atm_strikes(dd, fd, vol, tau):
    fwd, sd = SPOT * fd / dd, vol * math.sqrt(tau)
    for dt, qdt in QL_DELTA.items():
        for is_call in (True, False):
            calc = ql.BlackDeltaCalculator(ql.Option.Call if is_call else ql.Option.Put, qdt,
                                           SPOT, dd, fd, sd)
            for m in (-2.0, -0.3, 0.0, 0.4, 2.5):
                k = fwd * math.exp(m * sd)
                ours = delta_from_strike(k, fwd, vol, tau, is_call=is_call, delta_type=dt,
                                         base_df=fd)
                assert ours == pytest.approx(calc.deltaFromStrike(k), abs=2e-15)
            for d in (0.05, 0.10, 0.25, 0.40):
                delta = d if is_call else -d
                try:
                    theirs = calc.strikeFromDelta(delta)
                except RuntimeError:  # above the premium-adjusted maximum
                    with pytest.raises(ValueError):
                        strike_from_delta(delta, fwd, vol, tau, delta_type=dt, base_df=fd)
                    continue
                ours = strike_from_delta(delta, fwd, vol, tau, delta_type=dt, base_df=fd)
                # closed forms: QuantLib's inverse normal (about 1e-9); solved: its Brent at 1e-10
                assert ours == pytest.approx(theirs, rel=3e-9 if dt in ("spot", "forward")
                                             else 2e-10)
        for atm, qatm in (("dns", ql.DeltaVolQuote.AtmDeltaNeutral),
                          ("forward", ql.DeltaVolQuote.AtmFwd)):
            calc = ql.BlackDeltaCalculator(ql.Option.Call, qdt, SPOT, dd, fd, sd)
            assert atm_strike(fwd, vol, tau, atm_type=atm, delta_type=dt) == pytest.approx(
                calc.atmStrike(qatm), rel=1e-15)


# --------------------------------------------------------------------------- barriers

PRICE_GRID = list(itertools.product(((0.043, 0.021), (0.01, 0.035), (-0.005, 0.02)),
                                    (0.06, 0.10, 0.25), (7, 91, 365, 1095)))


@pytest.mark.parametrize("rates,vol,days", PRICE_GRID)
def test_barrier_options(rates, vol, days):
    rd, rf = rates
    tau = days / 365.0
    dd, fd = math.exp(-rd * tau), math.exp(-rf * tau)
    engine = ql.AnalyticBarrierEngine(_process(rd, rf, vol))
    for bt, qbt in QL_BARRIER.items():
        barriers = (1.12, 1.20, 1.45) if bt.startswith("up") else (1.05, 0.98, 0.80)
        for h, k, is_call, rebate in itertools.product(barriers, (0.95, 1.08, 1.15, 1.30),
                                                       (True, False), (0.0, 0.01)):
            option = ql.BarrierOption(
                qbt, h, rebate,
                ql.PlainVanillaPayoff(ql.Option.Call if is_call else ql.Option.Put, k),
                ql.EuropeanExercise(TODAY + days))
            option.setPricingEngine(engine)
            ours = barrier_price(SPOT, k, h, tau, dd, fd, vol, is_call=is_call, barrier_type=bt,
                                 rebate=rebate)
            assert ours == pytest.approx(option.NPV(), abs=1e-13)


@pytest.mark.parametrize("rates,vol,days", PRICE_GRID)
def test_touch_options_and_their_greeks(rates, vol, days):
    rd, rf = rates
    tau = days / 365.0
    dd, fd = math.exp(-rd * tau), math.exp(-rf * tau)
    process = _process(rd, rf, vol)
    for h in (0.80, 0.98, 1.05, 1.12, 1.20, 1.45):
        direction = "up" if h > SPOT else "down"
        payoff = ql.CashOrNothingPayoff(ql.Option.Call if direction == "up" else ql.Option.Put,
                                        h, 1.0)
        args = (SPOT, h, tau, dd, fd, vol)
        for at_expiry in (False, True):
            option = ql.VanillaOption(payoff, ql.AmericanExercise(TODAY, TODAY + days, at_expiry))
            option.setPricingEngine(ql.AnalyticDigitalAmericanEngine(process))
            ours = one_touch_price(*args, direction=direction, pay_at_hit=not at_expiry)
            assert ours == pytest.approx(option.NPV(), abs=1e-13)
            if not at_expiry:
                g = touch_greeks(*args, direction=direction, pay_at_hit=True)
                assert g.delta == pytest.approx(option.delta(), abs=1e-12)
                assert g.gamma == pytest.approx(option.gamma(), abs=1e-10)
        option = ql.VanillaOption(payoff, ql.AmericanExercise(TODAY, TODAY + days, True))
        option.setPricingEngine(ql.AnalyticDigitalAmericanKOEngine(process))
        assert no_touch_price(*args, direction=direction) == pytest.approx(option.NPV(),
                                                                           abs=1e-13)


# --------------------------------------------------------------------------- Vanna-Volga

VV_GRID = list(itertools.product(((0.043, 0.021), (0.01, 0.035)), (30, 182, 365),
                                 ((0.085, -0.012, 0.003), (0.12, 0.025, 0.008)),
                                 ("spot", "forward", "spot_pa")))


def _quantlib_bumps(spot, strike, barrier, tau, dd, fd, vol, *, is_call, barrier_type, rebate):
    """Vega, vanna and volga with the bumps of QuantLib's VannaVolgaBarrierEngine."""
    def p(s, v):
        return barrier_price(s, strike, barrier, tau, dd, fd, v, is_call=is_call,
                             barrier_type=barrier_type, rebate=rebate)

    h, ds = 1e-4, 1e-4 * spot
    v0, v1, v2 = p(spot, vol), p(spot, vol + h), p(spot, vol + h + h)
    vega = (v1 - v0) / h
    volga = ((v2 - v1) / h - vega) / h
    delta0 = (p(spot + ds, vol) - p(spot - ds, vol)) / (2 * ds)
    delta1 = (p(spot + ds, vol + h) - p(spot - ds, vol + h)) / (2 * ds)
    return Greeks(v0, delta0, 0.0, vega, (delta1 - delta0) / h, volga)


def _quantlib_vv(rd, rf, days, atm, rr, bf, dt):
    tau = days / 365.0
    dd, fd = math.exp(-rd * tau), math.exp(-rf * tau)
    vc, vp = atm + bf + rr / 2, atm + bf - rr / 2
    qdt = QL_DELTA[dt]

    def quote(v):
        return ql.QuoteHandle(ql.SimpleQuote(v))

    engine = ql.VannaVolgaBarrierEngine(
        ql.DeltaVolQuoteHandle(ql.DeltaVolQuote(quote(atm), qdt, tau,
                                                ql.DeltaVolQuote.AtmDeltaNeutral)),
        ql.DeltaVolQuoteHandle(ql.DeltaVolQuote(-0.25, quote(vp), tau, qdt)),
        ql.DeltaVolQuoteHandle(ql.DeltaVolQuote(0.25, quote(vc), tau, qdt)),
        quote(SPOT),
        ql.YieldTermStructureHandle(ql.FlatForward(TODAY, rd, A365)),
        ql.YieldTermStructureHandle(ql.FlatForward(TODAY, rf, A365)))
    # QuantLib's own pillar strikes, so that its inverse normal does not enter the comparison
    sd = math.sqrt(tau)
    kp = ql.BlackDeltaCalculator(ql.Option.Put, qdt, SPOT, dd, fd, vp * sd).strikeFromDelta(-0.25)
    kc = ql.BlackDeltaCalculator(ql.Option.Call, qdt, SPOT, dd, fd, vc * sd).strikeFromDelta(0.25)
    ka = ql.BlackDeltaCalculator(ql.Option.Call, qdt, SPOT, dd, fd, atm * sd).atmStrike(
        ql.DeltaVolQuote.AtmDeltaNeutral)
    return engine, VannaVolgaPillars(kp, vp, ka, atm, kc, vc), tau, dd, fd


def _ql_barrier(engine, bt, h, k, is_call, rebate, days):
    option = ql.BarrierOption(
        QL_BARRIER[bt], h, rebate,
        ql.PlainVanillaPayoff(ql.Option.Call if is_call else ql.Option.Put, k),
        ql.EuropeanExercise(TODAY + days))
    option.setPricingEngine(engine)
    return option.NPV()


@pytest.mark.parametrize("rates,days,quotes,dt", VV_GRID)
def test_vanna_volga_barriers_with_quantlib_bumps(monkeypatch, rates, days, quotes, dt):
    monkeypatch.setattr(vv_module, "barrier_greeks", _quantlib_bumps)
    engine, pillars, tau, dd, fd = _quantlib_vv(*rates, days, *quotes, dt)
    for bt in QL_BARRIER:
        barriers = (1.11, 1.16, 1.25) if bt.startswith("up") else (1.06, 1.00, 0.93)
        for h, k, is_call in itertools.product(barriers, (1.02, 1.085, 1.14), (True, False)):
            for rebate in (0.0, 0.004) if bt.endswith("out") else (0.0,):
                ours = vanna_volga_barrier_price(SPOT, k, h, tau, dd, fd, pillars,
                                                 is_call=is_call, barrier_type=bt, rebate=rebate)
                theirs = _ql_barrier(engine, bt, h, k, is_call, rebate, days)
                if ours.price > ours.vanilla_price:
                    # a knock-out worth more than the vanilla through its rebate: QuantLib caps
                    # it at the vanilla (its strike volatility within its 1e-6 accuracy)
                    assert theirs == pytest.approx(ours.vanilla_price, abs=1e-6)
                    continue
                # QuantLib's implied volatility (1e-6) and the rounding its bumps amplify
                assert ours.price == pytest.approx(theirs, abs=1e-6)


@pytest.mark.parametrize("rates,days,quotes,dt", VV_GRID[::4])
def test_vanna_volga_barriers_with_exact_greeks(rates, days, quotes, dt):
    """The difference from QuantLib is the truncation error of its one-sided bumps."""
    engine, pillars, tau, dd, fd = _quantlib_vv(*rates, days, *quotes, dt)
    for bt, h in (("up_out", 1.16), ("down_out", 1.0), ("up_in", 1.16), ("down_in", 1.0)):
        for k, is_call in itertools.product((1.02, 1.085, 1.14), (True, False)):
            ours = vanna_volga_barrier_price(SPOT, k, h, tau, dd, fd, pillars, is_call=is_call,
                                             barrier_type=bt)
            assert ours.price == pytest.approx(_ql_barrier(engine, bt, h, k, is_call, 0.0, days),
                                               abs=1e-4)


@pytest.mark.parametrize("rates,days,quotes,dt", VV_GRID[::3])
def test_vanna_volga_vanilla(rates, days, quotes, dt):
    """QuantLib returns its Vanna-Volga vanilla for a knock-in whose barrier is behind the spot."""
    engine, pillars, tau, dd, fd = _quantlib_vv(*rates, days, *quotes, dt)
    fwd = SPOT * fd / dd
    for k, is_call in itertools.product((0.95, 1.0, 1.04, 1.085, 1.12, 1.2), (True, False)):
        theirs = _ql_barrier(engine, "up_in", SPOT * 0.999, k, is_call, 0.0, days)
        ours = vanilla_price(SPOT, k, tau, dd, fd, vanna_volga_vol(k, fwd, tau, pillars),
                             is_call=is_call)
        assert ours == pytest.approx(theirs, abs=1e-6)  # QuantLib's implied vol at 1e-6
