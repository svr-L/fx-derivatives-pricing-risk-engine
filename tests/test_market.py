"""Multi-currency curves, FX forwards and curves implied by FX swap points."""

import math
from datetime import date, timedelta

import pytest
from fi_pricing.term_structure import DiscountCurve

from fx_pricing.conventions import FxPair
from fx_pricing.market import (
    CurrencyCurves,
    FxForwardCurve,
    FxMarket,
    FxSwapQuote,
    implied_curve_from_swap_points,
)

VD = date(2025, 1, 2)
EURUSD = FxPair("EUR", "USD")
SPOT = 1.0850
TENORS = ["SN", "1W", "1M", "3M", "6M", "1Y", "2Y", "5Y"]


def _curve(zero, nodes=(0, 30, 91, 182, 365, 730, 1095, 1826, 2557, 3652)) -> DiscountCurve:
    dfs = [1.0] + [math.exp(-zero(t / 365.0) * t / 365.0) for t in nodes[1:]]
    return DiscountCurve.from_discount_factors(list(nodes), dfs, VD, interpolation="log_linear_df")


USD = _curve(lambda t: 0.043 - 0.006 * (1.0 - math.exp(-t / 3.0)))
EUR = _curve(lambda t: 0.021 + 0.004 * (1.0 - math.exp(-t / 4.0)))


def _points_from(base: DiscountCurve, quote: DiscountCurve) -> list[FxSwapQuote]:
    forwards = FxForwardCurve(EURUSD, VD, SPOT, base, quote)
    return [FxSwapQuote(t, forwards.points(EURUSD.value_date(VD, t))) for t in TENORS]


def test_forward_at_the_spot_date_is_the_spot() -> None:
    forwards = FxForwardCurve(EURUSD, VD, SPOT, EUR, USD)
    assert forwards.forward(forwards.spot_date) == pytest.approx(SPOT, abs=1e-15)
    # Higher USD rates than EUR rates: EURUSD trades at a premium forward.
    assert forwards.points(EURUSD.value_date(VD, "1Y")) > 0.0


def test_implied_curve_reprices_every_quote() -> None:
    quotes = [FxSwapQuote(t, p) for t, p in zip(TENORS, (1.4, 10.1, 43.9, 126.5, 243.0,
                                                          448.7, 780.2, 1425.0), strict=True)]
    result = implied_curve_from_swap_points(EURUSD, VD, SPOT, quotes, USD)
    assert max(abs(e) for e in result.repricing_errors_pips) < 1e-9
    forwards = FxForwardCurve(EURUSD, VD, SPOT, result.curve, USD)
    for quote in quotes:
        assert forwards.points(EURUSD.value_date(VD, quote.tenor)) == pytest.approx(
            quote.points, abs=1e-9
        )


def test_implied_curve_recovers_the_curve_that_generated_the_points() -> None:
    """A log-linear curve with nodes on the pillar dates is recovered node by node."""
    pillars = [EURUSD.value_date(VD, t) for t in TENORS]
    days = [0] + [(d - VD).days for d in pillars]
    true = DiscountCurve.from_discount_factors(
        days, [1.0] + [EUR.df_days(t) * math.exp(0.0015 * t / 365.0) for t in days[1:]],
        VD, interpolation="log_linear_df",
    )
    result = implied_curve_from_swap_points(EURUSD, VD, SPOT, _points_from(true, USD), USD)
    for node, df in zip(result.node_dates, result.discount_factors, strict=True):
        assert df == pytest.approx(true.df(node, VD), abs=1e-14)


def test_collateral_in_the_base_currency_implies_the_quote_curve() -> None:
    quotes = _points_from(EUR, USD)
    result = implied_curve_from_swap_points(
        EURUSD, VD, SPOT, quotes, EUR, collateral_is_base=True
    )
    assert max(abs(e) for e in result.repricing_errors_pips) < 1e-9
    one_year = EURUSD.value_date(VD, "1Y")
    assert result.curve.df(one_year, VD) == pytest.approx(USD.df(one_year, VD), abs=1e-6)


def test_currency_curves_and_market() -> None:
    implied = implied_curve_from_swap_points(
        EURUSD, VD, SPOT, _points_from(EUR.bumped(-15.0), USD), USD
    ).curve
    curves = CurrencyCurves(VD, {("EUR", "EUR"): EUR, ("USD", "USD"): USD})
    curves = curves.with_curve("EUR", "USD", implied)
    for tenor_days in (182, 365, 730, 1826):
        assert curves.basis_bp("EUR", "USD", tenor_days) == pytest.approx(-15.0, abs=0.2)
    market = FxMarket(curves, {"EURUSD": SPOT})
    forwards = market.forward_curve(EURUSD, collateral="USD")
    assert forwards.base_curve is implied and forwards.quote_curve is USD
    with pytest.raises(KeyError, match="collateralised in EUR"):
        market.forward_curve(EURUSD, collateral="EUR")
    with pytest.raises(KeyError, match="no spot rate"):
        FxMarket(curves, {}).forward_curve(EURUSD, collateral="USD")


def test_inputs_are_validated() -> None:
    with pytest.raises(ValueError, match="same value date"):
        implied_curve_from_swap_points(
            EURUSD, VD, SPOT, [FxSwapQuote("12M", 1.0), FxSwapQuote("1Y", 2.0)], USD
        )
    with pytest.raises(ValueError, match="non-positive forward"):
        implied_curve_from_swap_points(EURUSD, VD, SPOT, [FxSwapQuote("1Y", -20000.0)], USD)
    wrong_date = DiscountCurve.from_discount_factors(
        [0, 365], [1.0, 0.97], VD + timedelta(days=1), interpolation="log_linear_df"
    )
    with pytest.raises(ValueError, match="not the valuation date"):
        FxForwardCurve(EURUSD, VD, SPOT, wrong_date, USD)
