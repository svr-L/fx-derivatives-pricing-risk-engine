"""Vanna-Volga: identities of the method and the dated functions."""

import itertools
import math
from datetime import date

import numpy as np
import pytest
from fi_pricing.term_structure import DiscountCurve

from fx_pricing import (
    DeltaQuotes,
    FxBarrierOption,
    FxForwardCurve,
    FxPair,
    FxTouchOption,
    FxVolSurface,
    VannaVolgaPillars,
    atm_strike,
    barrier_greeks,
    barrier_price,
    no_touch_price,
    one_touch_price,
    strike_from_delta,
    touch_probability,
    vanilla_price,
    vanna_volga_barrier,
    vanna_volga_barrier_price,
    vanna_volga_touch,
    vanna_volga_touch_price,
    vanna_volga_vol,
)
from fx_pricing.vanna_volga import pillar_greeks

SPOT = 1.0850
CASES = list(itertools.product(((0.043, 0.021), (0.01, 0.035)), (30, 182, 730),
                               ((0.085, -0.012, 0.003), (0.12, 0.025, 0.008))))


def _setup(rates, days, quotes):
    (rd, rf), (atm, rr, bf) = rates, quotes
    tau = days / 365.0
    dd, fd = math.exp(-rd * tau), math.exp(-rf * tau)
    fwd = SPOT * fd / dd
    vc, vp = atm + bf + rr / 2, atm + bf - rr / 2
    pillars = VannaVolgaPillars(
        strike_from_delta(-0.25, fwd, vp, tau, delta_type="spot", base_df=fd), vp,
        atm_strike(fwd, atm, tau), atm,
        strike_from_delta(0.25, fwd, vc, tau, delta_type="spot", base_df=fd), vc)
    return tau, dd, fd, fwd, pillars


@pytest.mark.parametrize("rates,days,quotes", CASES)
def test_vanna_volga_smile_goes_through_the_pillars(rates, days, quotes):
    tau, dd, fd, fwd, pil = _setup(rates, days, quotes)
    for k, v in zip(pil.strikes, pil.vols, strict=True):
        assert vanna_volga_vol(k, fwd, tau, pil) == pytest.approx(v, abs=1e-13)


@pytest.mark.parametrize("rates,days,quotes", CASES)
def test_knock_out_with_an_unreachable_barrier_is_the_vanna_volga_vanilla(rates, days, quotes):
    """The weights of a vanilla are the Castagna-Mercurio ones, survival is one."""
    tau, dd, fd, fwd, pil = _setup(rates, days, quotes)
    for k, is_call in itertools.product((0.98, 1.05, 1.10, 1.18), (True, False)):
        r = vanna_volga_barrier_price(SPOT, k, 60.0, tau, dd, fd, pil, is_call=is_call,
                                      barrier_type="up_out")
        cm = vanilla_price(SPOT, k, tau, dd, fd, vanna_volga_vol(k, fwd, tau, pil),
                           is_call=is_call)
        assert r.survival_probability == 1.0
        assert r.price == pytest.approx(cm, rel=1e-12, abs=1e-15)


@pytest.mark.parametrize("rates,days,quotes", CASES)
def test_flat_smile_gives_black_scholes(rates, days, quotes):
    tau, dd, fd, fwd, pil = _setup(rates, days, quotes)
    flat = VannaVolgaPillars(pil.put_strike, pil.atm_vol, pil.atm_strike, pil.atm_vol,
                             pil.call_strike, pil.atm_vol)
    sigma = pil.atm_vol
    for bt, h in (("up_out", 1.2), ("down_out", 0.97), ("up_in", 1.2), ("down_in", 0.97)):
        for k, is_call in itertools.product((1.0, 1.1), (True, False)):
            r = vanna_volga_barrier_price(SPOT, k, h, tau, dd, fd, flat, is_call=is_call,
                                          barrier_type=bt)
            bs = barrier_price(SPOT, k, h, tau, dd, fd, sigma, is_call=is_call, barrier_type=bt)
            # knock-ins are vanilla minus knock-out: the cancellation leaves about 1e-16
            assert r.price == pytest.approx(bs, rel=1e-12, abs=5e-16)
            assert r.adjustment == pytest.approx(0.0, abs=1e-15)
    for direction, h in (("up", 1.2), ("down", 0.97)):
        r = vanna_volga_touch_price(SPOT, h, tau, dd, fd, flat, direction=direction,
                                    pay_at_hit=True)
        assert r.price == pytest.approx(
            one_touch_price(SPOT, h, tau, dd, fd, sigma, direction=direction, pay_at_hit=True),
            rel=1e-12)


@pytest.mark.parametrize("rates,days,quotes", CASES)
def test_parities(rates, days, quotes):
    tau, dd, fd, fwd, pil = _setup(rates, days, quotes)
    for direction, h in (("up", 1.16), ("down", 1.0)):
        for k, is_call in itertools.product((1.0, 1.085, 1.14), (True, False)):
            args = (SPOT, k, h, tau, dd, fd, pil)
            out = vanna_volga_barrier_price(*args, is_call=is_call, barrier_type=direction + "_out")
            inn = vanna_volga_barrier_price(*args, is_call=is_call, barrier_type=direction + "_in")
            assert 0.0 <= out.price <= out.vanilla_price and 0.0 <= inn.price
            assert out.price + inn.price == pytest.approx(out.vanilla_price, rel=1e-14, abs=1e-16)
            # a knock-in rebate is a Vanna-Volga no-touch
            with_rebate = vanna_volga_barrier_price(*args, is_call=is_call,
                                                    barrier_type=direction + "_in", rebate=0.01)
            nt = vanna_volga_touch_price(SPOT, h, tau, dd, fd, pil, direction=direction,
                                         kind="no_touch")
            assert with_rebate.price == pytest.approx(inn.price + 0.01 * nt.price, rel=1e-14)
            assert with_rebate.bs_price == pytest.approx(barrier_price(
                SPOT, k, h, tau, dd, fd, pil.atm_vol, is_call=is_call,
                barrier_type=direction + "_in", rebate=0.01), rel=1e-14)
        ot = vanna_volga_touch_price(SPOT, h, tau, dd, fd, pil, direction=direction)
        nt = vanna_volga_touch_price(SPOT, h, tau, dd, fd, pil, direction=direction,
                                     kind="no_touch")
        assert ot.price + nt.price == pytest.approx(dd, rel=1e-15)
        assert ot.bs_price == pytest.approx(
            one_touch_price(SPOT, h, tau, dd, fd, pil.atm_vol, direction=direction), rel=1e-14)
        assert nt.bs_price == pytest.approx(
            no_touch_price(SPOT, h, tau, dd, fd, pil.atm_vol, direction=direction), rel=1e-14)
        assert ot.survival_probability == pytest.approx(
            1.0 - touch_probability(SPOT, h, tau, dd, fd, pil.atm_vol, direction=direction))
        hit = vanna_volga_touch_price(SPOT, h, tau, dd, fd, pil, direction=direction,
                                      pay_at_hit=True)
        assert 0.0 <= hit.price <= 1.0


def test_weights_hedge_vega_vanna_and_volga():
    tau, dd, fd, fwd, pil = _setup((0.043, 0.021), 182, (0.085, -0.012, 0.003))
    r = vanna_volga_barrier_price(SPOT, 1.10, 1.16, tau, dd, fd, pil, is_call=True,
                                  barrier_type="up_out")
    g = barrier_greeks(SPOT, 1.10, 1.16, tau, dd, fd, pil.atm_vol, is_call=True,
                       barrier_type="up_out")
    hedge = pillar_greeks(SPOT, tau, dd, fd, pil) @ np.array(r.weights)
    assert hedge == pytest.approx([g.vega, g.vanna, g.volga], rel=1e-12)


def test_validation():
    tau, dd, fd, fwd, pil = _setup((0.043, 0.021), 182, (0.085, -0.012, 0.003))
    with pytest.raises(ValueError, match="knocked"):
        vanna_volga_barrier_price(SPOT, 1.1, 1.08, tau, dd, fd, pil, is_call=True,
                                  barrier_type="up_out")
    with pytest.raises(ValueError, match="positive time"):
        vanna_volga_touch_price(SPOT, 1.2, 0.0, dd, fd, pil, direction="up")
    with pytest.raises(ValueError, match="increasing"):
        VannaVolgaPillars(1.1, 0.08, 1.05, 0.08, 1.2, 0.08)


# --------------------------------------------------------------------------- dated trades

VD = date(2025, 1, 2)
PAIR = FxPair("EUR", "USD")
NODES = (0, 30, 91, 182, 365, 730, 1095, 1826)


def _curve(rate):
    return DiscountCurve.from_discount_factors(
        NODES, [math.exp(-rate(d / 365) * d / 365) for d in NODES], VD)


FC = FxForwardCurve(PAIR, VD, SPOT, _curve(lambda t: 0.021 + 0.004 * (1 - math.exp(-t / 4))),
                    _curve(lambda t: 0.043 - 0.006 * (1 - math.exp(-t / 3))))


@pytest.fixture(scope="module")
def surface():
    return FxVolSurface.from_quotes([
        DeltaQuotes("1M", 0.0735, -0.0060, 0.0021),
        DeltaQuotes("3M", 0.0760, -0.0075, 0.0024),
        DeltaQuotes("6M", 0.0780, -0.0085, 0.0026),
        DeltaQuotes("1Y", 0.0800, -0.0095, 0.0028),
    ], FC)


def test_dated_barrier_uses_the_smile_of_its_expiry(surface):
    for tenor in ("3M", "5M"):
        expiry, delivery = PAIR.option_dates(VD, tenor) if tenor == "3M" else (
            date(2025, 6, 2), PAIR.spot_date(date(2025, 6, 2)))
        opt = FxBarrierOption(PAIR, 1.10, 1.16, "up_out", expiry, delivery, notional=10e6)
        r = vanna_volga_barrier(opt, FC, surface)
        smile = surface.smile(expiry, delivery)
        s = FC.spot_date
        low = vanna_volga_barrier_price(
            SPOT, 1.10, 1.16, (expiry - VD).days / 365, FC.quote_discount(s, delivery),
            FC.base_discount(s, delivery), smile.vanna_volga_pillars(), is_call=True,
            barrier_type="up_out", vanilla_vol=smile.vol(1.10))
        assert r.premium == pytest.approx(10e6 * low.price, rel=1e-14)
        assert r.pv == pytest.approx(r.premium * FC.quote_curve.df(s, VD), rel=1e-15)
        assert r.vanilla_vol == smile.vol(1.10)
        assert r.pillars == smile.vanna_volga_pillars()
        # passing the smile itself gives the same price
        assert vanna_volga_barrier(opt, FC, smile).premium == r.premium
    wrong = surface.smiles[0]
    with pytest.raises(ValueError, match="not the one of this option"):
        vanna_volga_barrier(opt, FC, wrong)


def test_dated_touch(surface):
    ot = FxTouchOption.from_tenor(PAIR, VD, "3M", 1.04, "down", payout=1e6)
    nt = FxTouchOption.from_tenor(PAIR, VD, "3M", 1.04, "down", kind="no_touch", payout=1e6)
    a, b = vanna_volga_touch(ot, FC, surface), vanna_volga_touch(nt, FC, surface)
    s = FC.spot_date
    assert a.premium + b.premium == pytest.approx(1e6 * FC.quote_discount(s, ot.delivery),
                                                  rel=1e-14)
    assert math.isnan(a.vanilla_vol)


def test_one_touch_market_pattern(surface):
    """Unlikely touches trade above their Black-Scholes value, likely ones below.

    With the EURUSD put skew a distant downside one-touch has negative vanna and
    positive volga, both costly to hedge; near the spot both signs flip.
    """
    far = FxTouchOption.from_tenor(PAIR, VD, "3M", 1.00, "down", payout=1e6)
    near = FxTouchOption.from_tenor(PAIR, VD, "3M", 1.065, "down", payout=1e6)
    assert vanna_volga_touch(far, FC, surface).adjustment > 0.0
    assert vanna_volga_touch(near, FC, surface).adjustment < 0.0
