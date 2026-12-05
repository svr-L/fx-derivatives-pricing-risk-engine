"""A published example: EURPLN one month, 12 August 2009.

Janek, A. (2011), "The vanna-volga method for derivatives pricing", MPRA paper 36127,
section 5.2 and table 5.1: spot 4.1511, PLN rate 3.2291% (ACT/365), EUR rate 0.52%
(ACT/360), forward deltas, ATM where the call and put deltas are 50%, ATM volatility
15.7025%, 25-delta risk reversal 2.35% and butterfly 0.68%, 10-delta 4.105% and
2.005% (smile strangles), and the Vanna-Volga prices of the 10-delta options.

The source prints five decimals and does not state every day count; matching it
needs the forward to the delivery (31 days from the spot date) and the variance to the
expiry (29 days from the trade date), which is how this library treats FX options.
"""

import math
from datetime import date

import pytest
from fi_pricing.term_structure import DiscountCurve

from fx_pricing import (
    DeltaQuotes,
    FxForwardCurve,
    FxPair,
    FxSmile,
    SmileConvention,
    black_price,
    strike_from_delta,
    vanna_volga_vol,
)
from fx_pricing import calendars as calendars_module
from fx_pricing.calendars import HolidayCalendar

TRADE = date(2009, 8, 12)


class _WeekendsOnly(HolidayCalendar):
    """Stand-in for the Warsaw calendar, which has no weekday holiday in these weeks."""

    name = "weekends"

    def _holidays(self, year):
        return set()


@pytest.fixture()
def market(monkeypatch):
    monkeypatch.setitem(calendars_module._CALENDARS, "PLN", _WeekendsOnly)
    pair = FxPair("EUR", "PLN")
    days = list(range(0, 400, 5))
    pln = DiscountCurve.from_discount_factors(days, [math.exp(-0.032291 * d / 365) for d in days],
                                              TRADE)
    eur = DiscountCurve.from_discount_factors(days, [math.exp(-0.0052 * d / 360) for d in days],
                                              TRADE)
    return pair, FxForwardCurve(pair, TRADE, 4.1511, eur, pln)


def test_dates_strikes_and_vanna_volga_prices(market):
    pair, fc = market
    expiry, delivery = pair.option_dates(TRADE, "1M")
    assert (fc.spot_date, expiry, delivery) == (date(2009, 8, 14), date(2009, 9, 10),
                                                date(2009, 9, 14))
    convention = SmileConvention(delta_type="forward", strangle="smile")
    smile = FxSmile.from_quotes(DeltaQuotes("1M", 0.157025, 0.0235, 0.0068), fc, convention)
    pillars = smile.vanna_volga_pillars()
    # table 5.1: strikes of the 25-delta put, ATM and 25-delta call
    assert pillars.strikes == pytest.approx((4.04577, 4.16470, 4.30712), abs=2e-5)
    assert pillars.vols == pytest.approx((0.152075, 0.157025, 0.175575), abs=1e-12)
    forward, tau = smile.forward, smile.tau
    discount = fc.quote_discount(fc.spot_date, delivery)
    # the 10-delta strikes at the quoted 10-delta smile volatilities
    k10c = strike_from_delta(0.10, forward, 0.157025 + 0.02005 + 0.04105 / 2, tau,
                             delta_type="forward")
    k10p = strike_from_delta(-0.10, forward, 0.157025 + 0.02005 - 0.04105 / 2, tau,
                             delta_type="forward")
    assert (k10c, k10p) == pytest.approx((4.47540, 3.93569), abs=3e-5)
    # Black-Scholes at the ATM volatility and Vanna-Volga ("VV exact") call prices in PLN
    table = {4.47540: (0.00395, 0.01125), 4.30712: (0.02319, 0.02989),
             4.16470: (0.07128, 0.07128), 4.04577: (0.14350, 0.14165),
             3.93569: (0.23324, 0.23332)}
    for strike, (bs, vv) in table.items():
        at_atm = discount * black_price(forward, strike, tau, 0.157025, is_call=True)
        vv_vol = vanna_volga_vol(strike, forward, tau, pillars)
        assert at_atm == pytest.approx(bs, abs=2e-5)
        assert discount * black_price(forward, strike, tau, vv_vol, is_call=True) == (
            pytest.approx(vv, abs=2e-5))
