"""Calendar rules and date arithmetic, without QuantLib."""

from datetime import date

import pytest

from fx_pricing.calendars import (
    HolidayCalendar,
    JointCalendar,
    Target,
    UnitedStatesSettlement,
    currency_calendar,
    register_currency_calendar,
)

US = UnitedStatesSettlement()
EURUSD = JointCalendar(Target(), US)


@pytest.mark.parametrize(
    "day",
    [
        date(2025, 1, 1),
        date(2025, 1, 20),  # Martin Luther King Jr. Day
        date(2025, 2, 17),  # Washington's Birthday
        date(2025, 5, 26),  # Memorial Day
        date(2025, 6, 19),  # Juneteenth
        date(2025, 7, 4),
        date(2025, 9, 1),  # Labor Day
        date(2025, 10, 13),  # Columbus Day
        date(2025, 11, 11),  # Veterans Day
        date(2025, 11, 27),  # Thanksgiving
        date(2025, 12, 25),
    ],
)
def test_us_federal_holidays_2025(day: date) -> None:
    assert not US.is_business_day(day)


@pytest.mark.parametrize(
    ("day", "is_open"),
    [
        (date(2021, 6, 18), True),  # no Juneteenth before 2022
        (date(2022, 6, 20), False),  # Juneteenth on a Sunday moves to Monday
        (date(2027, 6, 18), False),  # ...and on a Saturday to Friday
        (date(2021, 12, 31), False),  # New Year 2022 is a Saturday
        (date(2027, 7, 5), False),  # 4 July 2027 is a Sunday
        (date(2027, 12, 24), False),  # Christmas 2027 is a Saturday
        (date(2025, 4, 18), True),  # Good Friday is not a US settlement holiday
    ],
)
def test_us_weekend_observance(day: date, is_open: bool) -> None:
    assert US.is_business_day(day) is is_open


def test_joint_calendar_closes_when_any_member_closes() -> None:
    assert not EURUSD.is_business_day(date(2025, 4, 18))  # TARGET only
    assert not EURUSD.is_business_day(date(2025, 7, 4))  # US only
    assert EURUSD.is_business_day(date(2025, 7, 3))
    nested = JointCalendar(EURUSD, US)
    assert len(nested.calendars) == 2


def test_end_of_month_rule() -> None:
    assert EURUSD.is_end_of_month(date(2025, 2, 28))
    assert EURUSD.advance(date(2025, 2, 28), 1, "M", "modified_following", True) == date(2025, 3, 31)
    assert EURUSD.advance(date(2025, 2, 28), 1, "M", "modified_following", False) == date(2025, 3, 28)
    # 31 May 2025 is a Saturday, so 30 May is the last business day of the month.
    assert EURUSD.end_of_month(date(2025, 5, 2)) == date(2025, 5, 30)


def test_advance_by_days_counts_business_days() -> None:
    assert EURUSD.advance(date(2025, 7, 2), 2, "D") == date(2025, 7, 7)
    assert EURUSD.advance(date(2025, 7, 7), -2, "D") == date(2025, 7, 2)
    assert EURUSD.advance(date(2025, 7, 5), 0, "D") == date(2025, 7, 7)


def test_unknown_currency_and_registration() -> None:
    with pytest.raises(ValueError, match="no calendar for 'XYZ'"):
        currency_calendar("XYZ")

    class NoHolidays(HolidayCalendar):
        name = "no holidays"

        def _holidays(self, year: int) -> set[date]:
            return set()

    register_currency_calendar("XYZ", NoHolidays)
    assert currency_calendar("XYZ").is_business_day(date(2025, 12, 25))
