"""FX date rules: tenors, spot dates, forward value dates and option dates."""

from datetime import date, timedelta

import pytest

from fx_pricing.calendars import Target, UnitedStatesSettlement
from fx_pricing.conventions import FxPair, Tenor

EURUSD = FxPair("EUR", "USD")


def test_tenor_parsing() -> None:
    assert Tenor.parse("SN") == Tenor(1, "D")
    assert Tenor.parse("1w") == Tenor(1, "W")
    assert Tenor.parse("18M") == Tenor(18, "M")
    assert str(Tenor(2, "Y")) == "2Y"
    for bad in ("ON", "TN", "3Q", "M3", "0M"):
        with pytest.raises(ValueError):
            Tenor.parse(bad)


def test_pair_validation() -> None:
    with pytest.raises(ValueError):
        FxPair("EUR", "EUR")
    with pytest.raises(ValueError):
        FxPair("eur", "USD")
    with pytest.raises(ValueError):
        FxPair("EUR", "USD", spot_lag=-1)
    assert EURUSD.name == "EURUSD"


@pytest.mark.parametrize(
    ("trade", "spot"),
    [
        (date(2025, 1, 2), date(2025, 1, 6)),  # ordinary T+2 over a weekend
        (date(2025, 1, 4), date(2025, 1, 8)),  # Saturday trade: count from Monday
        (date(2025, 7, 3), date(2025, 7, 7)),  # US holiday on T+1 still counts
        (date(2025, 7, 2), date(2025, 7, 7)),  # US holiday on T+2 rolls the spot date
        (date(2025, 12, 23), date(2025, 12, 29)),  # TARGET holidays are skipped
    ],
)
def test_spot_date(trade: date, spot: date) -> None:
    assert EURUSD.spot_date(trade) == spot


def test_value_dates_follow_the_end_of_month_rule() -> None:
    # Spot is 28 February 2025, the last business day of the month.
    trade = date(2025, 2, 26)
    assert EURUSD.spot_date(trade) == date(2025, 2, 28)
    assert EURUSD.value_date(trade, "1M") == date(2025, 3, 31)
    assert EURUSD.value_date(trade, "1M", end_of_month=False) == date(2025, 3, 28)
    assert EURUSD.value_date(trade, "SN") == date(2025, 3, 3)


def test_week_tenor_option_fixes_the_expiry_first() -> None:
    expiry, delivery = EURUSD.option_dates(date(2025, 1, 2), "1W")
    assert expiry == date(2025, 1, 9)
    assert delivery == EURUSD.spot_date(expiry) == date(2025, 1, 13)


def test_month_tenor_option_fixes_the_delivery_first() -> None:
    expiry, delivery = EURUSD.option_dates(date(2025, 1, 2), "6M")
    assert delivery == EURUSD.value_date(date(2025, 1, 2), "6M") == date(2025, 7, 7)
    assert expiry == date(2025, 7, 3)
    assert EURUSD.spot_date(expiry) == delivery


def test_expiry_falls_back_only_when_the_natural_expiry_is_a_us_holiday() -> None:
    """The documented edge case, checked over four years of trade dates."""
    target, us = Target(), UnitedStatesSettlement()
    fallbacks = 0
    day = date(2024, 1, 1)
    while day <= date(2027, 12, 31):
        for tenor in ("1M", "3M", "6M", "1Y", "2Y"):
            expiry, delivery = EURUSD.option_dates(day, tenor)
            assert EURUSD.pair_calendar.is_business_day(expiry)
            assert expiry < delivery
            if EURUSD.spot_date(expiry) != delivery:
                fallbacks += 1
                assert EURUSD.spot_date(expiry) < delivery
                assert not us.is_business_day(target.advance(delivery, -2, "D"))
        day += timedelta(days=1)
    assert 0 < fallbacks < 0.05 * 5 * 1461
