"""Black-Scholes barrier and touch options: identities, greeks and dated trades."""

import itertools
import math
from datetime import date

import pytest
from fi_pricing.term_structure import DiscountCurve

from fx_pricing import (
    FxBarrierOption,
    FxForwardCurve,
    FxPair,
    FxTouchOption,
    FxVanilla,
    barrier_greeks,
    barrier_price,
    black_scholes_barrier,
    black_scholes_touch,
    garman_kohlhagen,
    no_touch_price,
    one_touch_price,
    touch_greeks,
    touch_probability,
    vanilla_price,
)

SPOT = 1.0850
CASES = list(itertools.product(((0.043, 0.021), (0.01, 0.035)), (0.06, 0.15), (30, 365, 1095)))


def _dfs(rd, rf, days):
    tau = days / 365.0
    return tau, math.exp(-rd * tau), math.exp(-rf * tau)


@pytest.mark.parametrize("rates,vol,days", CASES)
def test_in_plus_out_is_the_vanilla(rates, vol, days):
    tau, dd, fd = _dfs(*rates, days)
    for (direction, h), k, is_call in itertools.product(
        (("up", 1.15), ("down", 1.02)), (0.98, 1.08, 1.20), (True, False)
    ):
        out = barrier_price(SPOT, k, h, tau, dd, fd, vol, is_call=is_call,
                            barrier_type=direction + "_out")
        inn = barrier_price(SPOT, k, h, tau, dd, fd, vol, is_call=is_call,
                            barrier_type=direction + "_in")
        van = vanilla_price(SPOT, k, tau, dd, fd, vol, is_call=is_call)
        assert out + inn == pytest.approx(van, rel=1e-14, abs=5e-16)
        assert out >= -1e-17 and inn >= -1e-17


@pytest.mark.parametrize("rates,vol,days", CASES)
def test_rebates_are_touch_options(rates, vol, days):
    tau, dd, fd = _dfs(*rates, days)
    for direction, h in (("up", 1.15), ("down", 1.02)):
        hit = one_touch_price(SPOT, h, tau, dd, fd, vol, direction=direction, pay_at_hit=True)
        nt = no_touch_price(SPOT, h, tau, dd, fd, vol, direction=direction)
        for k, is_call in itertools.product((0.98, 1.20), (True, False)):
            args = (SPOT, k, h, tau, dd, fd, vol)
            for kind, value in (("out", hit), ("in", nt)):
                bt = f"{direction}_{kind}"
                with_rebate = barrier_price(*args, is_call=is_call, barrier_type=bt, rebate=0.02)
                without = barrier_price(*args, is_call=is_call, barrier_type=bt)
                assert with_rebate - without == pytest.approx(0.02 * value, rel=1e-12, abs=1e-16)


@pytest.mark.parametrize("rates,vol,days", CASES)
def test_touch_parity_and_probability(rates, vol, days):
    tau, dd, fd = _dfs(*rates, days)
    for direction, h in (("up", 1.15), ("down", 1.02), ("up", 1.0851), ("down", 0.70)):
        p = touch_probability(SPOT, h, tau, dd, fd, vol, direction=direction)
        assert 0.0 <= p <= 1.0
        ot = one_touch_price(SPOT, h, tau, dd, fd, vol, direction=direction)
        nt = no_touch_price(SPOT, h, tau, dd, fd, vol, direction=direction)
        assert ot == pytest.approx(dd * p, rel=1e-14, abs=1e-16)
        assert ot + nt == pytest.approx(dd, rel=1e-14)
        # paying at the hit is worth more than at the delivery when rates are positive
        assert one_touch_price(SPOT, h, tau, dd, fd, vol, direction=direction,
                               pay_at_hit=True) >= ot - 1e-16


def test_far_barriers_leave_the_vanilla():
    tau, dd, fd = _dfs(0.043, 0.021, 365)
    for k, is_call in itertools.product((0.95, 1.10, 1.30), (True, False)):
        van = vanilla_price(SPOT, k, tau, dd, fd, 0.09, is_call=is_call)
        for bt, h in (("up_out", 50.0), ("down_out", 0.02)):
            assert barrier_price(SPOT, k, h, tau, dd, fd, 0.09, is_call=is_call,
                                 barrier_type=bt) == pytest.approx(van, rel=1e-14, abs=1e-16)
    assert touch_probability(SPOT, 50.0, tau, dd, fd, 0.09, direction="up") < 1e-300


def _fd(f, x, h):
    return (8.0 * (f(x + h) - f(x - h)) - (f(x + 2 * h) - f(x - 2 * h))) / (12.0 * h)


@pytest.mark.parametrize("rates,vol,days", CASES[::3])
def test_exact_greeks_match_finite_differences(rates, vol, days):
    tau, dd, fd = _dfs(*rates, days)
    for bt, h, k, is_call, rebate in itertools.product(
        ("down_in", "down_out", "up_in", "up_out"), (0.97, 1.20), (1.0, 1.1), (True, False),
        (0.0, 0.01),
    ):
        if (bt.startswith("up") and h < SPOT) or (bt.startswith("down") and h > SPOT):
            continue

        def price(s, v, _k=k, _h=h, _c=is_call, _bt=bt, _r=rebate):
            return barrier_price(s, _k, _h, tau, dd, fd, v, is_call=_c, barrier_type=_bt,
                                 rebate=_r)

        g = barrier_greeks(SPOT, k, h, tau, dd, fd, vol, is_call=is_call, barrier_type=bt,
                           rebate=rebate)
        assert g.price == pytest.approx(price(SPOT, vol), rel=1e-14, abs=5e-16)
        assert g.delta == pytest.approx(_fd(lambda s: price(s, vol), SPOT, 1e-4), abs=1e-9)
        assert g.vega == pytest.approx(_fd(lambda v: price(SPOT, v), vol, 1e-4), abs=1e-9)
        assert g.gamma == pytest.approx(
            _fd(lambda s: _fd(lambda x: price(x, vol), s, 1e-3), SPOT, 1e-3), abs=1e-5,
            rel=1e-5)
        assert g.vanna == pytest.approx(
            _fd(lambda v: _fd(lambda x: price(x, v), SPOT, 1e-3), vol, 1e-3), abs=1e-5,
            rel=1e-5)
        assert g.volga == pytest.approx(
            _fd(lambda v: _fd(lambda w: price(SPOT, w), v, 1e-3), vol, 1e-3), abs=1e-5,
            rel=1e-5)
    for direction, h in (("up", 1.15), ("down", 1.02)):
        for kind, at_hit in (("one_touch", True), ("one_touch", False), ("no_touch", False)):
            g = touch_greeks(SPOT, h, tau, dd, fd, vol, direction=direction, kind=kind,
                             pay_at_hit=at_hit)

            def unit(s, v, _h=h, _d=direction, _kind=kind, _hit=at_hit):
                if _kind == "no_touch":
                    return no_touch_price(s, _h, tau, dd, fd, v, direction=_d)
                return one_touch_price(s, _h, tau, dd, fd, v, direction=_d, pay_at_hit=_hit)

            assert g.price == pytest.approx(unit(SPOT, vol), rel=1e-14, abs=5e-16)
            assert g.delta == pytest.approx(_fd(lambda s: unit(s, vol), SPOT, 1e-4), abs=1e-8)
            assert g.vega == pytest.approx(_fd(lambda v: unit(SPOT, v), vol, 1e-4), abs=1e-8)


def test_spot_beyond_the_barrier_is_an_error():
    tau, dd, fd = _dfs(0.043, 0.021, 182)
    for bt, h in (("up_out", 1.08), ("up_in", SPOT), ("down_out", 1.09), ("down_in", SPOT)):
        with pytest.raises(ValueError, match="knocked"):
            barrier_price(SPOT, 1.1, h, tau, dd, fd, 0.1, is_call=True, barrier_type=bt)
    with pytest.raises(ValueError, match="already beyond"):
        one_touch_price(SPOT, 1.08, tau, dd, fd, 0.1, direction="up")
    with pytest.raises(ValueError, match="unknown barrier type"):
        barrier_price(SPOT, 1.1, 1.2, tau, dd, fd, 0.1, is_call=True, barrier_type="up_and_out")


def test_expiry_today():
    assert barrier_price(SPOT, 1.0, 1.2, 0.0, 1.0, 1.0, 0.1, is_call=True,
                         barrier_type="up_out") == pytest.approx(0.085)
    assert barrier_price(SPOT, 1.0, 1.2, 0.0, 1.0, 1.0, 0.1, is_call=True, barrier_type="up_in",
                         rebate=0.01) == pytest.approx(0.01)
    assert no_touch_price(SPOT, 1.2, 0.0, 0.999, 1.0, 0.1, direction="up") == 0.999
    assert one_touch_price(SPOT, 1.2, 0.0, 0.999, 1.0, 0.1, direction="up") == 0.0


def test_pay_at_hit_needs_a_real_closed_form():
    tau, dd, fd = _dfs(-0.05, -0.05, 365)
    with pytest.raises(ValueError, match="no real solution"):
        one_touch_price(SPOT, 1.15, tau, dd, fd, 0.01, direction="up", pay_at_hit=True)


# --------------------------------------------------------------------------- dated trades

VD = date(2025, 1, 2)
PAIR = FxPair("EUR", "USD")
NODES = (0, 30, 91, 182, 365, 730, 1095, 1826)


def _curve(rate):
    return DiscountCurve.from_discount_factors(
        NODES, [math.exp(-rate(d / 365) * d / 365) for d in NODES], VD)


FC = FxForwardCurve(PAIR, VD, SPOT, _curve(lambda t: 0.021 + 0.004 * (1 - math.exp(-t / 4))),
                    _curve(lambda t: 0.043 - 0.006 * (1 - math.exp(-t / 3))))


@pytest.mark.parametrize("tenor", ["1W", "3M", "1Y", "2Y"])
def test_dated_barrier_without_barrier_risk_is_garman_kohlhagen(tenor):
    for k, is_call in itertools.product((1.02, 1.12), (True, False)):
        gk = garman_kohlhagen(FxVanilla.from_tenor(PAIR, VD, tenor, k, is_call=is_call,
                                                   notional=5e6), FC, 0.085)
        opt = FxBarrierOption.from_tenor(PAIR, VD, tenor, k, 60.0, "up_out", is_call=is_call,
                                         notional=5e6)
        r = black_scholes_barrier(opt, FC, 0.085)
        # fi-pricing's norm_cdf, 0.5 (1 + erf(x / sqrt 2)), is exact to 1e-16 in absolute
        # terms but not relative ones: the one-week call struck at 1.12 (1.4e-10 per unit)
        # differs by 2e-17 per unit from the barrier formula's normal distribution.
        tol = {"rel": 1e-13, "abs": 1e-15 * 5e6}
        assert r.premium == pytest.approx(gk.premium, **tol)
        assert r.pv == pytest.approx(gk.pv, **tol)
        assert r.vanilla_premium == pytest.approx(gk.premium, **tol)
        assert r.forward == gk.forward and r.vol_time == gk.vol_time
        # the delta of the premium is the spot delta
        assert r.delta / 5e6 == pytest.approx(gk.delta_spot, abs=1e-12)


def test_dated_touch_and_scaling():
    ot = FxTouchOption.from_tenor(PAIR, VD, "3M", 1.04, "down", payout=1e6)
    nt = FxTouchOption.from_tenor(PAIR, VD, "3M", 1.04, "down", kind="no_touch", payout=1e6)
    a, b = black_scholes_touch(ot, FC, 0.08), black_scholes_touch(nt, FC, 0.08)
    s = FC.spot_date
    assert a.premium + b.premium == pytest.approx(1e6 * FC.quote_discount(s, ot.delivery),
                                                  rel=1e-14)
    assert a.pv == pytest.approx(a.premium * FC.quote_curve.df(s, VD), rel=1e-15)
    assert a.touch_probability == b.touch_probability
    with pytest.raises(ValueError, match="no-touch can only pay"):
        FxTouchOption.from_tenor(PAIR, VD, "3M", 1.04, "down", kind="no_touch", pay_at_hit=True)
    with pytest.raises(ValueError, match="different pairs"):
        black_scholes_touch(FxTouchOption.from_tenor(FxPair("USD", "EUR"), VD, "3M", 0.95,
                                                     "up"), FC, 0.1)
