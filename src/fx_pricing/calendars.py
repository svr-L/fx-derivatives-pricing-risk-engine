"""Holiday calendars for FX settlement.

The calendars expose the same interface as ``fi_pricing.conventions.TargetCalendar``
(``is_business_day``, ``adjust``, ``workday`` and the rolls), so they can be passed
straight to the rates package's schedules and curve bootstrap. On top of that they add
what FX tenors need: ``advance`` by days, weeks, months or years, and the end-of-month
rule applied to business days.

``Target`` reuses the TARGET rules of ``fi_pricing``. ``UnitedStatesSettlement``
follows the US settlement calendar: federal holidays, moved to Friday when they fall on
a Saturday and to Monday when they fall on a Sunday. ``JointCalendar`` closes on any
day on which one of its members is closed.
"""

from __future__ import annotations

import calendar as _cal
from datetime import date, timedelta

from fi_pricing.conventions import add_months, target_holidays

_MONDAY, _THURSDAY, _SATURDAY, _SUNDAY = 0, 3, 5, 6


class HolidayCalendar:
    """Weekends plus a set of holidays per year, with business-day arithmetic."""

    name = "calendar"

    def __init__(self) -> None:
        self._cache: dict[int, frozenset[date]] = {}

    def _holidays(self, year: int) -> set[date]:
        raise NotImplementedError

    def holidays(self, year: int) -> frozenset[date]:
        if year not in self._cache:
            self._cache[year] = frozenset(self._holidays(year))
        return self._cache[year]

    def is_business_day(self, d: date) -> bool:
        return d.weekday() < 5 and d not in self.holidays(d.year)

    def roll_following(self, d: date) -> date:
        while not self.is_business_day(d):
            d += timedelta(days=1)
        return d

    def roll_preceding(self, d: date) -> date:
        while not self.is_business_day(d):
            d -= timedelta(days=1)
        return d

    def roll_modified_following(self, d: date) -> date:
        following = self.roll_following(d)
        return following if following.month == d.month else self.roll_preceding(d)

    def adjust(self, d: date, convention: str = "following") -> date:
        key = convention.strip().lower().replace("-", "_").replace(" ", "_")
        if key in {"none", "unadjusted"}:
            return d
        if key == "following":
            return self.roll_following(d)
        if key in {"modified_following", "mod_following", "mf"}:
            return self.roll_modified_following(d)
        if key == "preceding":
            return self.roll_preceding(d)
        raise ValueError(f"unsupported business-day convention: {convention!r}")

    def workday(self, start: date, n: int) -> date:
        """Move ``n`` business days from ``start``; ``n = 0`` returns ``start``."""
        step = 1 if n > 0 else -1
        out = start
        for _ in range(abs(n)):
            out += timedelta(days=step)
            while not self.is_business_day(out):
                out += timedelta(days=step)
        return out

    def is_end_of_month(self, d: date) -> bool:
        """True when ``d`` is the last business day of its month."""
        return self.roll_following(d + timedelta(days=1)).month != d.month

    def end_of_month(self, d: date) -> date:
        """Last business day of the month of ``d``."""
        return self.roll_preceding(date(d.year, d.month, _cal.monthrange(d.year, d.month)[1]))

    def advance(
        self,
        d: date,
        n: int,
        unit: str,
        convention: str = "following",
        end_of_month: bool = False,
    ) -> date:
        """Advance by ``n`` days (business days), weeks, months or years.

        Months and years follow the end-of-month rule when ``end_of_month`` is set:
        from the last business day of a month the result is the last business day of
        the target month. Otherwise the target date is adjusted with ``convention``.
        """
        key = unit.strip().upper()
        if n == 0:
            return self.adjust(d, convention)
        if key == "D":
            return self.workday(d, n)
        if key == "W":
            return self.adjust(d + timedelta(weeks=n), convention)
        if key in {"M", "Y"}:
            target = add_months(d, n if key == "M" else 12 * n)
            if end_of_month and self.is_end_of_month(d):
                return self.end_of_month(target)
            return self.adjust(target, convention)
        raise ValueError(f"unsupported time unit: {unit!r}")


class Target(HolidayCalendar):
    """TARGET, with its 1999-2001 history, as defined in ``fi_pricing``."""

    name = "TARGET"

    def _holidays(self, year: int) -> set[date]:
        return set(target_holidays(year))


def _observed(d: date) -> date:
    if d.weekday() == _SATURDAY:
        return d - timedelta(days=1)
    if d.weekday() == _SUNDAY:
        return d + timedelta(days=1)
    return d


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    first = date(year, month, 1)
    return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))


def _last_weekday(year: int, month: int, weekday: int) -> date:
    last = date(year, month, _cal.monthrange(year, month)[1])
    return last - timedelta(days=(last.weekday() - weekday) % 7)


class UnitedStatesSettlement(HolidayCalendar):
    """US settlement calendar (federal holidays with weekend observance)."""

    name = "US settlement"

    def _holidays(self, year: int) -> set[date]:
        days: set[date] = set()
        # New Year's Day: on a Saturday it is observed on 31 December of the year before.
        for y in (year, year + 1):
            observed = _observed(date(y, 1, 1))
            if observed.year == year:
                days.add(observed)
        if year >= 1983:
            days.add(_nth_weekday(year, 1, _MONDAY, 3))  # Martin Luther King Jr. Day
        if year >= 1971:
            days.add(_nth_weekday(year, 2, _MONDAY, 3))  # Washington's Birthday
            days.add(_last_weekday(year, 5, _MONDAY))  # Memorial Day
            days.add(_nth_weekday(year, 10, _MONDAY, 2))  # Columbus Day
        else:
            days.add(_observed(date(year, 2, 22)))
            days.add(_observed(date(year, 5, 30)))
        if year >= 2022:
            days.add(_observed(date(year, 6, 19)))  # Juneteenth
        days.add(_observed(date(year, 7, 4)))  # Independence Day
        days.add(_nth_weekday(year, 9, _MONDAY, 1))  # Labor Day
        if year <= 1970 or year >= 1978:
            days.add(_observed(date(year, 11, 11)))  # Veterans Day
        else:
            days.add(_nth_weekday(year, 10, _MONDAY, 4))
        days.add(_nth_weekday(year, 11, _THURSDAY, 4))  # Thanksgiving
        days.add(_observed(date(year, 12, 25)))  # Christmas
        return days


class JointCalendar(HolidayCalendar):
    """Closed whenever any member calendar is closed."""

    def __init__(self, *calendars: HolidayCalendar) -> None:
        super().__init__()
        members: list[HolidayCalendar] = []
        for cal in calendars:
            parts = cal.calendars if isinstance(cal, JointCalendar) else (cal,)
            for part in parts:
                if all(type(part) is not type(m) for m in members):
                    members.append(part)
        if not members:
            raise ValueError("a joint calendar needs at least one member")
        self.calendars: tuple[HolidayCalendar, ...] = tuple(members)
        self.name = " + ".join(m.name for m in members)

    def _holidays(self, year: int) -> set[date]:
        out: set[date] = set()
        for member in self.calendars:
            out |= member.holidays(year)
        return out


_CALENDARS: dict[str, type[HolidayCalendar]] = {
    "EUR": Target,
    "USD": UnitedStatesSettlement,
}


def currency_calendar(currency: str) -> HolidayCalendar:
    """Settlement calendar of a currency."""
    try:
        return _CALENDARS[currency.upper()]()
    except KeyError:
        known = ", ".join(sorted(_CALENDARS))
        raise ValueError(
            f"no calendar for {currency!r}; available: {known}. Add one with "
            "register_currency_calendar."
        ) from None


def register_currency_calendar(currency: str, calendar_type: type[HolidayCalendar]) -> None:
    """Register the settlement calendar class of a currency."""
    if len(currency) != 3 or not currency.isalpha():
        raise ValueError("currency must be a three-letter code")
    _CALENDARS[currency.upper()] = calendar_type
