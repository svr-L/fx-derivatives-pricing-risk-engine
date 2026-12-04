"""Garman-Kohlhagen identities, without QuantLib."""

import math
from datetime import date

import pytest
from fi_pricing.term_structure import DiscountCurve

from fx_pricing.conventions import FxPair
from fx_pricing.market import FxForwardCurve
from fx_pricing.options import FxVanilla, garman_kohlhagen

VD = date(2025, 1, 2)
EURUSD = FxPair("EUR", "USD")
SPOT, VOL = 1.0850, 0.085


def _curve(zero) -> DiscountCurve:
    nodes = (0, 30, 91, 182, 365, 730, 1095, 1826)
    dfs = [1.0] + [math.exp(-zero(t / 365.0) * t / 365.0) for t in nodes[1:]]
    return DiscountCurve.from_discount_factors(list(nodes), dfs, VD, interpolation="log_linear_df")


FORWARDS = FxForwardCurve(
    EURUSD, VD, SPOT,
    _curve(lambda t: 0.021 + 0.004 * (1.0 - math.exp(-t / 4.0))),
    _curve(lambda t: 0.043 - 0.006 * (1.0 - math.exp(-t / 3.0))),
)


@pytest.mark.parametrize("tenor", ["1W", "1M", "6M", "2Y"])
@pytest.mark.parametrize("strike", [1.00, 1.09, 1.20])
def test_put_call_parity_on_the_delivery_forward(tenor: str, strike: float) -> None:
    call = garman_kohlhagen(FxVanilla.from_tenor(EURUSD, VD, tenor, strike), FORWARDS, VOL)
    put = garman_kohlhagen(
        FxVanilla.from_tenor(EURUSD, VD, tenor, strike, is_call=False), FORWARDS, VOL
    )
    option = FxVanilla.from_tenor(EURUSD, VD, tenor, strike)
    discount = FORWARDS.quote_discount(FORWARDS.spot_date, option.delivery)
    assert call.premium - put.premium == pytest.approx(discount * (call.forward - strike), abs=1e-15)


@pytest.mark.parametrize("is_call", [True, False])
def test_delta_conventions_are_consistent(is_call: bool) -> None:
    option = FxVanilla.from_tenor(EURUSD, VD, "6M", 1.10, is_call=is_call)
    result = garman_kohlhagen(option, FORWARDS, VOL)
    base_df = FORWARDS.base_discount(FORWARDS.spot_date, option.delivery)
    assert result.delta_spot == pytest.approx(base_df * result.delta_forward, abs=1e-15)
    # Premium-adjusted spot delta is the spot delta minus the premium in base currency.
    assert result.delta_spot_premium_adjusted == pytest.approx(
        result.delta_spot - result.premium_base_fraction, abs=1e-15
    )


def test_premium_is_the_pv_carried_to_the_spot_date_and_scales_with_notional() -> None:
    unit = garman_kohlhagen(FxVanilla.from_tenor(EURUSD, VD, "1Y", 1.10), FORWARDS, VOL)
    big = garman_kohlhagen(
        FxVanilla.from_tenor(EURUSD, VD, "1Y", 1.10, notional=1e6), FORWARDS, VOL
    )
    spot_df = FORWARDS.quote_curve.df(FORWARDS.spot_date, VD)
    assert unit.pv == pytest.approx(unit.premium * spot_df, abs=1e-16)
    assert big.pv == pytest.approx(1e6 * unit.pv, rel=1e-14)
    assert big.delta_spot == pytest.approx(unit.delta_spot, abs=1e-16)


def test_variance_runs_to_expiry_and_discounting_to_delivery() -> None:
    option = FxVanilla.from_tenor(EURUSD, VD, "6M", 1.09)
    result = garman_kohlhagen(option, FORWARDS, VOL)
    assert result.vol_time == pytest.approx((option.expiry - VD).days / 365.0)
    later = FxVanilla(EURUSD, 1.09, option.expiry, date(2025, 7, 21))
    moved = garman_kohlhagen(later, FORWARDS, VOL)
    assert moved.vol_time == result.vol_time
    assert moved.forward != result.forward


def test_zero_volatility_gives_the_discounted_intrinsic_value() -> None:
    option = FxVanilla.from_tenor(EURUSD, VD, "1Y", 1.05)
    result = garman_kohlhagen(option, FORWARDS, 0.0)
    discount = FORWARDS.quote_discount(FORWARDS.spot_date, option.delivery)
    assert result.premium == pytest.approx(discount * (result.forward - 1.05), abs=1e-15)
    assert result.delta_forward == 1.0
    assert result.vega == 0.0


def test_inputs_are_validated() -> None:
    with pytest.raises(ValueError, match="different pairs"):
        garman_kohlhagen(
            FxVanilla(FxPair("EUR", "USD", spot_lag=1), 1.1, date(2025, 6, 2), date(2025, 6, 4)),
            FORWARDS, VOL,
        )
    with pytest.raises(ValueError, match="expired"):
        garman_kohlhagen(FxVanilla(EURUSD, 1.1, date(2024, 12, 2), date(2024, 12, 4)),
                         FORWARDS, VOL)
    with pytest.raises(ValueError):
        FxVanilla(EURUSD, 1.1, date(2025, 6, 4), date(2025, 6, 2))
