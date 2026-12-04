"""FX pairs, tenors and the date rules of spot, forward and option trades.

Spot date (``FxPair.spot_date``)
    Count ``spot_lag`` business days on the calendar of the pair's non-USD
    currencies, then roll forward to the first day that is also a USD business day.
    A USD holiday on T+1 therefore still counts as a business day; only the spot date
    itself has to be good in USD. For pairs with USD this is the rule implemented by
    QuantLib's ``FxSwapRateHelper`` with a US trading calendar.

Forward value dates (``FxPair.value_date``)
    Spot date plus the tenor on the joint calendar of both currencies and USD,
    modified following, with the end-of-month rule: from the last business day of a
    month, a month tenor lands on the last business day of the target month.

Option dates (``FxPair.option_dates``)
    Day and week tenors fix the expiry first (trade date plus the tenor, rolled
    forward on the joint calendar of the two currencies) and deliver on its spot date.
    Month and year tenors fix the delivery first, as the forward value date, and
    expire on the latest business day of both currencies whose spot date is the
    delivery. When no such day exists, because the natural expiry is a holiday in one
    of the two currencies (for EURUSD, a US holiday), the expiry moves to the previous
    business day and the delivery stays the one implied by the tenor. Market systems
    treat this case in more than one way.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, timedelta

from .calendars import HolidayCalendar, JointCalendar, currency_calendar

_TENOR = re.compile(r"^(\d+)([DWMY])$")


@dataclass(frozen=True)
class Tenor:
    """A period counted from the spot date: ``SN``, ``1W``, ``3M``, ``2Y`` and so on."""

    n: int
    unit: str

    def __post_init__(self) -> None:
        if self.n <= 0 or self.unit not in {"D", "W", "M", "Y"}:
            raise ValueError("a tenor needs a positive length and a unit among D, W, M, Y")

    @classmethod
    def parse(cls, text: str | Tenor) -> Tenor:
        if isinstance(text, Tenor):
            return text
        key = text.strip().upper()
        if key == "SN":
            return cls(1, "D")
        if key in {"ON", "TN"}:
            raise ValueError(
                f"{key} settles before the spot date; only spot-starting tenors are supported"
            )
        match = _TENOR.match(key)
        if match is None:
            raise ValueError(f"cannot parse tenor {text!r}")
        return cls(int(match.group(1)), match.group(2))

    def __str__(self) -> str:
        return "SN" if (self.n, self.unit) == (1, "D") else f"{self.n}{self.unit}"


@dataclass(frozen=True)
class FxPair:
    """A currency pair quoted as units of ``quote`` per one unit of ``base``.

    ``pip`` is the size of one forward point (1e-4 for EURUSD, 1e-2 for USDJPY).
    """

    base: str
    quote: str
    spot_lag: int = 2
    pip: float = 1e-4

    def __post_init__(self) -> None:
        for ccy in (self.base, self.quote):
            if len(ccy) != 3 or not ccy.isalpha() or not ccy.isupper():
                raise ValueError(f"currency codes must be three upper-case letters: {ccy!r}")
        if self.base == self.quote:
            raise ValueError("base and quote currencies must differ")
        if self.spot_lag < 0:
            raise ValueError("spot_lag must be non-negative")
        if self.pip <= 0.0:
            raise ValueError("pip must be positive")

    @property
    def name(self) -> str:
        return self.base + self.quote

    @property
    def settlement_calendar(self) -> HolidayCalendar:
        """Calendar on which the spot lag is counted: the non-USD currencies."""
        currencies = [c for c in (self.base, self.quote) if c != "USD"]
        return JointCalendar(*(currency_calendar(c) for c in currencies))

    @property
    def pair_calendar(self) -> HolidayCalendar:
        """Both currencies of the pair; used for option expiries."""
        return JointCalendar(currency_calendar(self.base), currency_calendar(self.quote))

    @property
    def full_calendar(self) -> HolidayCalendar:
        """Both currencies and USD; spot and value dates must be good on it."""
        return JointCalendar(self.pair_calendar, currency_calendar("USD"))

    def spot_date(self, trade_date: date) -> date:
        settlement = self.settlement_calendar
        start = settlement.adjust(trade_date, "following")
        spot = settlement.advance(start, self.spot_lag, "D")
        return self.full_calendar.adjust(spot, "following")

    def value_date(
        self, trade_date: date, tenor: str | Tenor, *, end_of_month: bool = True
    ) -> date:
        """Settlement date of a forward for ``tenor``, counted from the spot date."""
        t = Tenor.parse(tenor)
        return self.full_calendar.advance(
            self.spot_date(trade_date), t.n, t.unit, "modified_following", end_of_month
        )

    def option_dates(self, trade_date: date, tenor: str | Tenor) -> tuple[date, date]:
        """``(expiry, delivery)`` of an option for ``tenor``; see the module docstring."""
        t = Tenor.parse(tenor)
        if t.unit in {"D", "W"}:
            days = t.n * (7 if t.unit == "W" else 1)
            expiry = self.pair_calendar.adjust(trade_date + timedelta(days=days), "following")
            return expiry, self.spot_date(expiry)
        delivery = self.value_date(trade_date, t)
        return self.expiry_for_delivery(delivery), delivery

    def expiry_for_delivery(self, delivery: date) -> date:
        """Latest expiry whose spot date is ``delivery``, or precedes it if none does.

        The spot date is non-decreasing in the trade date, so walking back from the
        delivery the first business day whose spot date is not after it is the answer.
        """
        calendar = self.pair_calendar
        candidate = delivery - timedelta(days=1)
        for _ in range(60):
            if calendar.is_business_day(candidate) and self.spot_date(candidate) <= delivery:
                return candidate
            candidate -= timedelta(days=1)
        raise ValueError(f"no expiry date found for delivery {delivery}")
