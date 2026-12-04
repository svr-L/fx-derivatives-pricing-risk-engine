"""Independent validation against QuantLib.

Calendars are compared day by day, spot and forward value dates against
``FxSwapRateHelper``, implied curves against QuantLib's bootstrap of FX swap points,
and Garman-Kohlhagen against ``AnalyticEuropeanEngine``, ``blackFormula`` and
``BlackDeltaCalculator``. The module is skipped when QuantLib is not installed
(``pip install -e ".[validation]"``).
"""

from __future__ import annotations

import math
import random
from datetime import date, timedelta

import pytest

ql = pytest.importorskip("QuantLib")

from fi_pricing.risk import parallel_curve_risk  # noqa: E402
from fi_pricing.term_structure import DiscountCurve  # noqa: E402

from fx_pricing.calendars import JointCalendar, Target, UnitedStatesSettlement  # noqa: E402
from fx_pricing.conventions import FxPair  # noqa: E402
from fx_pricing.market import (  # noqa: E402
    FxForwardCurve,
    FxSwapQuote,
    implied_curve_from_swap_points,
)
from fx_pricing.options import FxVanilla, garman_kohlhagen  # noqa: E402

VD = date(2025, 1, 2)
EURUSD = FxPair("EUR", "USD")
SPOT, VOL = 1.0850, 0.085
NODES = (0, 30, 91, 182, 365, 730, 1095, 1826, 2557, 3652)
QL_US = ql.UnitedStates(ql.UnitedStates.Settlement)
POINTS = {
    "SN": 1.42, "1W": 10.1, "2W": 20.3, "1M": 43.9, "2M": 86.0, "3M": 126.5, "6M": 243.0,
    "9M": 350.1, "1Y": 448.7, "18M": 625.0, "2Y": 780.2, "3Y": 1030.5, "5Y": 1425.0,
}


def qd(d: date):
    return ql.Date(d.day, d.month, d.year)


def to_date(d) -> date:
    return date(d.year(), d.month(), d.dayOfMonth())


def ql_period(tenor: str):
    return ql.Period(1, ql.Days) if tenor == "SN" else ql.Period(tenor)


def paired_curve(zero):
    """The same log-linear discount curve built in both libraries."""
    dfs = [1.0] + [math.exp(-zero(t / 365.0) * t / 365.0) for t in NODES[1:]]
    ours = DiscountCurve.from_discount_factors(list(NODES), dfs, VD, interpolation="log_linear_df")
    dates = [qd(VD + timedelta(days=t)) for t in NODES]
    return ours, ql.YieldTermStructureHandle(ql.DiscountCurve(dates, dfs, ql.Actual365Fixed()))


@pytest.fixture(autouse=True)
def evaluation_date():
    ql.Settings.instance().evaluationDate = qd(VD)
    yield


@pytest.fixture(scope="module")
def curves():
    usd, usd_handle = paired_curve(lambda t: 0.043 - 0.006 * (1.0 - math.exp(-t / 3.0)))
    eur, eur_handle = paired_curve(lambda t: 0.021 + 0.004 * (1.0 - math.exp(-t / 4.0)))
    return {"usd": usd, "usd_handle": usd_handle, "eur": eur, "eur_handle": eur_handle}


def _days(start: date, end: date):
    day = start
    while day <= end:
        yield day
        day += timedelta(days=1)


# ---------------------------------------------------------------------------
# Calendars and dates
# ---------------------------------------------------------------------------
def test_us_settlement_calendar_from_1990_to_2100() -> None:
    ours = UnitedStatesSettlement()
    mismatches = [
        d for d in _days(date(1990, 1, 1), date(2100, 12, 31))
        if ours.is_business_day(d) != QL_US.isBusinessDay(qd(d))
    ]
    assert not mismatches, mismatches[:10]


def test_joint_target_us_calendar_from_1999_to_2100() -> None:
    ours = JointCalendar(Target(), UnitedStatesSettlement())
    theirs = ql.JointCalendar(ql.TARGET(), QL_US)
    mismatches = [
        d for d in _days(date(1999, 1, 1), date(2100, 12, 31))
        if ours.is_business_day(d) != theirs.isBusinessDay(qd(d))
    ]
    assert not mismatches, mismatches[:10]


def test_calendar_advance_with_end_of_month() -> None:
    ours = JointCalendar(Target(), UnitedStatesSettlement())
    theirs = ql.JointCalendar(ql.TARGET(), QL_US)
    units = {"D": ql.Days, "W": ql.Weeks, "M": ql.Months, "Y": ql.Years}
    conventions = {"following": ql.Following, "modified_following": ql.ModifiedFollowing}
    rng = random.Random(3)
    for _ in range(5000):
        start = date(2000, 1, 1) + timedelta(days=rng.randint(0, 36000))
        n = rng.choice([1, 2, 3, 6, 9, 12, 18, 24])
        unit, conv = rng.choice("DWMY"), rng.choice(list(conventions))
        eom = rng.choice([True, False])
        assert qd(ours.advance(start, n, unit, conv, eom)) == theirs.advance(
            qd(start), n, units[unit], conventions[conv], eom
        )


def test_spot_and_value_dates_match_fx_swap_rate_helper(curves) -> None:
    spot = ql.QuoteHandle(ql.SimpleQuote(SPOT))
    mismatches = []
    for day in _days(date(2024, 1, 1), date(2027, 12, 31)):
        ql.Settings.instance().evaluationDate = qd(day)
        for tenor in POINTS:
            helper = ql.FxSwapRateHelper(
                ql.QuoteHandle(ql.SimpleQuote(0.001)), spot, ql_period(tenor), 2, ql.TARGET(),
                ql.ModifiedFollowing, True, False, curves["usd_handle"], QL_US,
            )
            ours = (EURUSD.spot_date(day), EURUSD.value_date(day, tenor))
            theirs = (to_date(helper.earliestDate()), to_date(helper.latestDate()))
            if ours != theirs:
                mismatches.append((day, tenor, ours, theirs))
    assert not mismatches, mismatches[:5]


# ---------------------------------------------------------------------------
# Curves implied by FX swap points
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("collateral_is_base", [False, True])
def test_implied_curve_matches_quantlib_bootstrap(curves, collateral_is_base: bool) -> None:
    collateral, handle = (
        (curves["eur"], curves["eur_handle"]) if collateral_is_base
        else (curves["usd"], curves["usd_handle"])
    )
    ours = implied_curve_from_swap_points(
        EURUSD, VD, SPOT, [FxSwapQuote(t, p) for t, p in POINTS.items()], collateral,
        collateral_is_base=collateral_is_base,
    )
    spot = ql.QuoteHandle(ql.SimpleQuote(SPOT))
    helpers = [
        ql.FxSwapRateHelper(
            ql.QuoteHandle(ql.SimpleQuote(p * EURUSD.pip)), spot, ql_period(t), 2, ql.TARGET(),
            ql.ModifiedFollowing, True, collateral_is_base, handle, QL_US,
        )
        for t, p in POINTS.items()
    ]
    theirs = ql.PiecewiseLogLinearDiscount(qd(VD), helpers, ql.Actual365Fixed()).nodes()
    assert list(ours.node_dates) == [to_date(d) for d, _ in theirs]
    # QuantLib's bootstrap stops at its default accuracy of about 1e-12; with EUR
    # collateral that leaves a few 1e-13 on its side (ours reprices to 1e-12 pips).
    for df, (_, ql_df) in zip(ours.discount_factors, theirs, strict=True):
        assert df == pytest.approx(ql_df, abs=1e-12)


# ---------------------------------------------------------------------------
# Garman-Kohlhagen
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("days", [30, 182, 365, 1095])
@pytest.mark.parametrize("strike", [1.00, 1.08, 1.20])
@pytest.mark.parametrize("is_call", [True, False])
def test_garman_kohlhagen_matches_analytic_engine(curves, days, strike, is_call) -> None:
    """No spot lag and delivery on the expiry, which is what the engine assumes."""
    pair = FxPair("EUR", "USD", spot_lag=0)
    expiry = VD + timedelta(days=days)
    option = FxVanilla(pair, strike, expiry, expiry, is_call)

    def price(eur: DiscountCurve, usd: DiscountCurve):
        return garman_kohlhagen(option, FxForwardCurve(pair, VD, SPOT, eur, usd), VOL)

    ours = price(curves["eur"], curves["usd"])
    process = ql.GarmanKohlagenProcess(
        ql.QuoteHandle(ql.SimpleQuote(SPOT)), curves["eur_handle"], curves["usd_handle"],
        ql.BlackVolTermStructureHandle(
            ql.BlackConstantVol(qd(VD), ql.TARGET(), VOL, ql.Actual365Fixed())
        ),
    )
    theirs = ql.VanillaOption(
        ql.PlainVanillaPayoff(ql.Option.Call if is_call else ql.Option.Put, strike),
        ql.EuropeanExercise(qd(expiry)),
    )
    theirs.setPricingEngine(ql.AnalyticEuropeanEngine(process))
    assert ours.pv == pytest.approx(theirs.NPV(), abs=1e-15)
    assert ours.delta_spot == pytest.approx(theirs.delta(), abs=1e-14)
    assert ours.gamma_spot == pytest.approx(theirs.gamma(), abs=1e-13)
    assert ours.vega == pytest.approx(theirs.vega(), abs=1e-14)
    # Rates risk through the rates package's bump-and-reprice layer.
    rho_usd = parallel_curve_risk(lambda c: price(curves["eur"], c).pv, curves["usd"])
    rho_eur = parallel_curve_risk(lambda c: price(c, curves["usd"]).pv, curves["eur"])
    assert rho_usd.dv01 * 1e4 == pytest.approx(theirs.rho(), abs=1e-6)
    assert rho_eur.dv01 * 1e4 == pytest.approx(theirs.dividendRho(), abs=1e-6)


@pytest.mark.parametrize("tenor", ["1W", "1M", "3M", "6M", "1Y", "2Y", "5Y"])
@pytest.mark.parametrize("strike", [1.00, 1.09, 1.25])
@pytest.mark.parametrize("is_call", [True, False])
def test_premium_with_spot_and_delivery_lags_matches_black_formula(
    curves, tenor, strike, is_call
) -> None:
    option = FxVanilla.from_tenor(EURUSD, VD, tenor, strike, is_call=is_call)
    ours = garman_kohlhagen(option, FxForwardCurve(EURUSD, VD, SPOT, curves["eur"], curves["usd"]),
                            VOL)
    s = qd(EURUSD.spot_date(VD))
    d_usd = curves["usd_handle"].discount(qd(option.delivery)) / curves["usd_handle"].discount(s)
    d_eur = curves["eur_handle"].discount(qd(option.delivery)) / curves["eur_handle"].discount(s)
    std = VOL * math.sqrt(ql.Actual365Fixed().yearFraction(qd(VD), qd(option.expiry)))
    option_type = ql.Option.Call if is_call else ql.Option.Put
    theirs = ql.blackFormula(option_type, strike, SPOT * d_eur / d_usd, std, d_usd)
    assert ours.premium == pytest.approx(theirs, rel=1e-12, abs=1e-15)

    for delta_type, field in [
        (ql.DeltaVolQuote.Spot, "delta_spot"),
        (ql.DeltaVolQuote.Fwd, "delta_forward"),
        (ql.DeltaVolQuote.PaSpot, "delta_spot_premium_adjusted"),
        (ql.DeltaVolQuote.PaFwd, "delta_forward_premium_adjusted"),
    ]:
        calculator = ql.BlackDeltaCalculator(option_type, delta_type, SPOT, d_usd, d_eur, std)
        assert getattr(ours, field) == pytest.approx(
            calculator.deltaFromStrike(strike), abs=1e-14
        )
