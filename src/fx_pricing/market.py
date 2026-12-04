"""Multi-currency market: curves per collateral, implied curves and FX forwards.

Covered interest parity, counted from the spot date ``s`` of the pair, links the FX
forward to the discount curves of the two currencies *in the same collateral*:

    F(T) / S = [P_base(T) / P_base(s)] / [P_quote(T) / P_quote(s)]

The curve of a currency in a foreign collateral is not its own OIS curve: the gap is
the cross-currency basis. Market FX forwards come from FX swap points, so the usual
construction takes the collateral currency's OIS curve as given and implies the other
currency's curve from the swap points (``implied_curve_from_swap_points``), as
QuantLib's ``FxSwapRateHelper`` does.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date

from fi_pricing.term_structure import DiscountCurve
from scipy.optimize import brentq

from .conventions import FxPair, Tenor


def _check_value_date(curve: DiscountCurve, valuation_date: date, label: str) -> None:
    if curve.value_date is not None and curve.value_date != valuation_date:
        raise ValueError(
            f"{label} curve is dated {curve.value_date}, not the valuation date {valuation_date}"
        )


@dataclass(frozen=True)
class CurrencyCurves:
    """Discount curves keyed by ``(currency, collateral currency)``.

    A currency's own OIS curve is stored under ``(ccy, ccy)``; the curve of EUR cash
    flows collateralised in USD under ``("EUR", "USD")``.
    """

    valuation_date: date
    curves: Mapping[tuple[str, str], DiscountCurve] = field(default_factory=dict)

    def __post_init__(self) -> None:
        copied = dict(self.curves)
        for (ccy, collateral), curve in copied.items():
            if not isinstance(curve, DiscountCurve):
                raise TypeError(f"curve for {(ccy, collateral)} must be a DiscountCurve")
            _check_value_date(curve, self.valuation_date, f"{ccy} in {collateral}")
        object.__setattr__(self, "curves", copied)

    def curve(self, currency: str, collateral: str | None = None) -> DiscountCurve:
        key = (currency, collateral or currency)
        try:
            return self.curves[key]
        except KeyError:
            raise KeyError(f"no curve for {currency} collateralised in {key[1]}") from None

    def with_curve(self, currency: str, collateral: str, curve: DiscountCurve) -> CurrencyCurves:
        return CurrencyCurves(self.valuation_date, {**self.curves, (currency, collateral): curve})

    def basis_bp(self, currency: str, collateral: str, tenor_days: int) -> float:
        """Zero rate of ``currency`` in ``collateral`` minus its own OIS zero rate, in bp."""
        implied = self.curve(currency, collateral).zero(tenor_days)
        return (implied - self.curve(currency).zero(tenor_days)) * 1e4


@dataclass(frozen=True)
class FxForwardCurve:
    """FX forwards of a pair from its spot rate and two curves in one collateral."""

    pair: FxPair
    valuation_date: date
    spot: float
    base_curve: DiscountCurve
    quote_curve: DiscountCurve

    def __post_init__(self) -> None:
        if self.spot <= 0.0:
            raise ValueError("spot must be positive")
        _check_value_date(self.base_curve, self.valuation_date, self.pair.base)
        _check_value_date(self.quote_curve, self.valuation_date, self.pair.quote)

    @property
    def spot_date(self) -> date:
        return self.pair.spot_date(self.valuation_date)

    def base_discount(self, start: date, end: date) -> float:
        """Base-currency discount factor from ``start`` to ``end``."""
        vd = self.valuation_date
        return self.base_curve.df(end, vd) / self.base_curve.df(start, vd)

    def quote_discount(self, start: date, end: date) -> float:
        """Quote-currency discount factor from ``start`` to ``end``."""
        vd = self.valuation_date
        return self.quote_curve.df(end, vd) / self.quote_curve.df(start, vd)

    def forward(self, delivery: date) -> float:
        s = self.spot_date
        return self.spot * self.base_discount(s, delivery) / self.quote_discount(s, delivery)

    def points(self, delivery: date) -> float:
        """Forward minus spot, in pips of the pair."""
        return (self.forward(delivery) - self.spot) / self.pair.pip


@dataclass(frozen=True)
class FxMarket:
    """Curves of every currency in every collateral, plus FX spot rates by pair name."""

    curves: CurrencyCurves
    spots: Mapping[str, float]

    def __post_init__(self) -> None:
        object.__setattr__(self, "spots", dict(self.spots))

    def forward_curve(self, pair: FxPair, collateral: str) -> FxForwardCurve:
        try:
            spot = self.spots[pair.name]
        except KeyError:
            raise KeyError(f"no spot rate for {pair.name}") from None
        return FxForwardCurve(
            pair,
            self.curves.valuation_date,
            spot,
            self.curves.curve(pair.base, collateral),
            self.curves.curve(pair.quote, collateral),
        )


@dataclass(frozen=True)
class FxSwapQuote:
    """FX swap points for a spot-starting tenor, in pips of the pair."""

    tenor: str
    points: float


@dataclass(frozen=True)
class ImpliedCurveResult:
    curve: DiscountCurve
    node_dates: tuple[date, ...]
    discount_factors: tuple[float, ...]
    forwards: tuple[float, ...]
    repricing_errors_pips: tuple[float, ...]


def implied_curve_from_swap_points(
    pair: FxPair,
    valuation_date: date,
    spot: float,
    quotes: Sequence[FxSwapQuote],
    collateral_curve: DiscountCurve,
    *,
    collateral_is_base: bool = False,
    end_of_month: bool = True,
) -> ImpliedCurveResult:
    """Bootstrap the non-collateral currency's curve from FX swap points.

    With ``collateral_is_base=False`` (EURUSD under a USD collateral agreement) the
    quote-currency curve is given and the base-currency curve is implied; with
    ``True`` it is the other way round. Nodes sit on the forward value dates and the
    curve interpolates log-linearly in discount factors, so its discount factor at the
    spot date comes from the curve itself, as in QuantLib's bootstrap.
    """
    if spot <= 0.0:
        raise ValueError("spot must be positive")
    if not quotes:
        raise ValueError("at least one FX swap quote is required")
    _check_value_date(collateral_curve, valuation_date, "collateral")
    s = pair.spot_date(valuation_date)
    pillars = sorted(
        ((pair.value_date(valuation_date, Tenor.parse(q.tenor), end_of_month=end_of_month), q)
         for q in quotes),
        key=lambda item: item[0],
    )
    dates = [d for d, _ in pillars]
    if len(set(dates)) != len(dates):
        raise ValueError("two quotes settle on the same value date")
    if dates[0] <= valuation_date:
        raise ValueError("FX swap quotes must settle after the valuation date")

    def build(node_dates: list[date], dfs: list[float]) -> DiscountCurve:
        days = [(d - valuation_date).days for d in node_dates]
        return DiscountCurve.from_discount_factors(
            days, dfs, valuation_date, interpolation="log_linear_df"
        )

    def model_forward(curve: DiscountCurve, end: date) -> float:
        implied_ratio = curve.df(end, valuation_date) / curve.df(s, valuation_date)
        collateral_ratio = collateral_curve.df(end, valuation_date) / collateral_curve.df(
            s, valuation_date
        )
        if collateral_is_base:
            return spot * collateral_ratio / implied_ratio
        return spot * implied_ratio / collateral_ratio

    node_dates, dfs, forwards = [valuation_date], [1.0], []
    for end, quote in pillars:
        target = spot + quote.points * pair.pip
        if target <= 0.0:
            raise ValueError(f"{quote.tenor}: swap points imply a non-positive forward")

        def residual(df: float, _end: date = end, _target: float = target) -> float:
            return model_forward(build([*node_dates, _end], [*dfs, df]), _end) - _target

        lo, hi = 1e-6, 5.0
        if residual(lo) * residual(hi) > 0.0:
            raise ValueError(f"{quote.tenor}: could not bracket the implied discount factor")
        df_end = float(brentq(residual, lo, hi, xtol=1e-16, rtol=1e-15))
        node_dates.append(end)
        dfs.append(df_end)
        forwards.append(target)

    curve = build(node_dates, dfs)
    errors = tuple(
        (model_forward(curve, end) - fwd) / pair.pip
        for (end, _), fwd in zip(pillars, forwards, strict=True)
    )
    return ImpliedCurveResult(curve, tuple(node_dates), tuple(dfs), tuple(forwards), errors)
