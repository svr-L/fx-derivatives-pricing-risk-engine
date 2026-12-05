"""Delta conventions: deltas, strikes from deltas and ATM strikes."""

import itertools
import math
from datetime import date

import pytest
from fi_pricing.term_structure import DiscountCurve
from scipy.optimize import brentq

from fx_pricing import (
    FxForwardCurve,
    FxPair,
    FxVanilla,
    atm_strike,
    delta_from_strike,
    garman_kohlhagen,
    premium_adjusted_peak,
    strike_from_delta,
)

TYPES = ("spot", "forward", "spot_pa", "forward_pa")
FWD, BASE_DF = 1.0990, 0.981


@pytest.mark.parametrize("delta_type", TYPES)
@pytest.mark.parametrize("vol,tau", [(0.07, 7 / 365), (0.085, 0.5), (0.12, 2.0), (0.30, 5.0)])
def test_strike_from_delta_reproduces_the_delta(delta_type, vol, tau):
    _, peak = premium_adjusted_peak(FWD, vol, tau)
    for d in (0.05, 0.10, 0.25, 0.40):
        for delta in (d, -d):
            if delta_type.endswith("_pa") and delta > peak * 0.98:
                continue  # above the premium-adjusted maximum (0.397 at 30% over 5 years)
            k = strike_from_delta(delta, FWD, vol, tau, delta_type=delta_type, base_df=BASE_DF)
            back = delta_from_strike(k, FWD, vol, tau, is_call=delta > 0, delta_type=delta_type,
                                     base_df=BASE_DF)
            assert back == pytest.approx(delta, abs=1e-13)


def test_deltas_match_garman_kohlhagen():
    vd = date(2025, 1, 2)
    nodes = (0, 30, 182, 365, 730, 1826)
    usd = DiscountCurve.from_discount_factors(nodes, [math.exp(-0.043 * d / 365) for d in nodes], vd)
    eur = DiscountCurve.from_discount_factors(nodes, [math.exp(-0.021 * d / 365) for d in nodes], vd)
    pair = FxPair("EUR", "USD")
    fc = FxForwardCurve(pair, vd, 1.0850, eur, usd)
    for tenor, strike, is_call in itertools.product(("1W", "6M", "2Y"), (1.02, 1.10, 1.18),
                                                   (True, False)):
        opt = FxVanilla.from_tenor(pair, vd, tenor, strike, is_call=is_call)
        r = garman_kohlhagen(opt, fc, 0.09)
        base_df = fc.base_discount(fc.spot_date, opt.delivery)
        expected = {
            "forward": r.delta_forward,
            "spot": r.delta_spot,
            "forward_pa": r.delta_forward_premium_adjusted,
            "spot_pa": r.delta_spot_premium_adjusted,
        }
        for delta_type, value in expected.items():
            ours = delta_from_strike(strike, r.forward, 0.09, r.vol_time, is_call=is_call,
                                     delta_type=delta_type, base_df=base_df)
            assert ours == pytest.approx(value, abs=1e-15)


@pytest.mark.parametrize("delta_type", ["spot_pa", "forward_pa"])
def test_premium_adjusted_call_takes_the_strike_above_the_peak(delta_type):
    vol, tau = 0.25, 3.0
    peak_k, peak_fwd_delta = premium_adjusted_peak(FWD, vol, tau)
    scale = BASE_DF if delta_type == "spot_pa" else 1.0
    for x in (0.1, 0.25, peak_fwd_delta * 0.999):
        delta = x * scale
        k = strike_from_delta(delta, FWD, vol, tau, delta_type=delta_type, base_df=BASE_DF)
        assert k > peak_k
        # the other strike with the same delta lies below the peak
        def f(strike, _delta=delta):
            return delta_from_strike(strike, FWD, vol, tau, is_call=True, delta_type=delta_type,
                                     base_df=BASE_DF) - _delta

        other = brentq(f, 1e-6 * FWD, peak_k, xtol=1e-15)
        assert other < peak_k < k
        # the unadjusted strike of the same delta is the upper bound
        plain = strike_from_delta(delta, FWD, vol, tau, delta_type=delta_type[:-3],
                                  base_df=BASE_DF)
        assert k < plain


def test_premium_adjusted_peak_is_a_maximum():
    vol, tau = 0.2, 2.0
    k, top = premium_adjusted_peak(FWD, vol, tau)
    for bump in (0.999, 1.001):
        nearby = delta_from_strike(k * bump, FWD, vol, tau, is_call=True, delta_type="forward_pa")
        assert nearby < top
    assert delta_from_strike(k, FWD, vol, tau, is_call=True, delta_type="forward_pa") == (
        pytest.approx(top, abs=1e-15))
    with pytest.raises(ValueError, match="above its maximum"):
        strike_from_delta(top * 1.01, FWD, vol, tau, delta_type="forward_pa")


def test_premium_adjusted_put_strike_is_below_the_unadjusted_one():
    for vol, tau in ((0.08, 0.25), (0.3, 5.0)):
        for d in (0.1, 0.25, 0.5):
            pa = strike_from_delta(-d, FWD, vol, tau, delta_type="forward_pa")
            plain = strike_from_delta(-d, FWD, vol, tau, delta_type="forward")
            assert pa < plain
    # a premium-adjusted put delta beyond -1 still has a strike
    k = strike_from_delta(-1.05, FWD, 0.3, 5.0, delta_type="forward_pa")
    assert delta_from_strike(k, FWD, 0.3, 5.0, is_call=False, delta_type="forward_pa") == (
        pytest.approx(-1.05, abs=1e-13))


@pytest.mark.parametrize("delta_type", TYPES)
def test_delta_neutral_straddle(delta_type):
    vol, tau = 0.1, 1.5
    k = atm_strike(FWD, vol, tau, atm_type="dns", delta_type=delta_type)
    call = delta_from_strike(k, FWD, vol, tau, is_call=True, delta_type=delta_type, base_df=BASE_DF)
    put = delta_from_strike(k, FWD, vol, tau, is_call=False, delta_type=delta_type, base_df=BASE_DF)
    assert call + put == pytest.approx(0.0, abs=1e-15)
    assert atm_strike(FWD, vol, tau, atm_type="forward", delta_type=delta_type) == FWD


def test_validation():
    with pytest.raises(ValueError, match="unknown delta type"):
        strike_from_delta(0.25, FWD, 0.1, 1.0, delta_type="spot_premium")
    with pytest.raises(ValueError, match="non-zero"):
        strike_from_delta(0.0, FWD, 0.1, 1.0, delta_type="forward")
    with pytest.raises(ValueError, match="out of range"):
        strike_from_delta(1.0, FWD, 0.1, 1.0, delta_type="forward")
    with pytest.raises(ValueError, match="out of range"):
        strike_from_delta(-0.99, FWD, 0.1, 1.0, delta_type="spot", base_df=0.98)
    with pytest.raises(ValueError, match="base_df"):
        strike_from_delta(0.25, FWD, 0.1, 1.0, delta_type="spot")
    with pytest.raises(ValueError, match="positive volatility"):
        delta_from_strike(1.1, FWD, 0.0, 1.0, is_call=True, delta_type="forward")
    with pytest.raises(ValueError, match="unknown ATM type"):
        atm_strike(FWD, 0.1, 1.0, atm_type="spot")
