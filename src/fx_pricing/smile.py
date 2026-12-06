"""FX volatility smiles quoted in delta, fitted with SABR per tenor, and the surface.

Quotes
    For each tenor the market quotes the ATM volatility and, for the 25-delta wing
    (and often the 10-delta one), a risk reversal and a butterfly. On the smile, with
    ``sigma_c`` and ``sigma_p`` the volatilities of the call and put of that delta,

        RR = sigma_c - sigma_p
        BF_smile = (sigma_c + sigma_p) / 2 - sigma_ATM

    Most markets quote the butterfly as a *market* (broker) strangle instead: a
    strangle whose strikes are the delta strikes at the single volatility
    ``sigma_ATM + BF_market``, priced at that volatility. The smile must reprice that
    strangle, but its own delta strikes differ from the strangle's, and so does its
    smile strangle ``BF_smile``. Clark (2011, chapter 3) and Reiswich and Wystup (2010)
    describe the conventions.

Conventions (``SmileConvention``)
    The delta type (spot or forward, with or without premium adjustment, switching
    from one to the other at a cutoff tenor), the ATM type (delta-neutral straddle or
    forward) and the butterfly type (market or smile strangle). The default is EURUSD:
    spot delta up to and including one year, forward delta beyond, no premium
    adjustment, ATM delta-neutral straddle, market strangle.

Calibration (``calibrate_smile``)
    SABR with ``beta = 1`` per tenor, through ``fi_pricing.sabr.calibrate_sabr_smile``.
    Under the smile convention the delta strikes of the 25-delta wing are computed at
    their own volatilities ``sigma_ATM + BF +/- RR / 2`` and SABR is fitted to these two
    points and the ATM. Under the market convention the smile strangle is the unknown:
    for each trial value SABR is fitted to the three points, and the value is solved so
    that the fitted smile reprices the market strangle. Either way SABR matches the ATM
    and 25-delta quotes exactly, and these are also the pillars of the Vanna-Volga
    method.

    Three parameters cannot match the 10-delta quotes as well, in general. By default
    they are left out of the fit and ``SmileCalibration`` reports how far the smile is
    from them. With ``fit_ten_delta=True`` SABR fits all five quotes in least squares,
    each error measured in volatility (for a market strangle, its price error divided
    by its vega): under the smile convention with ``calibrate_sabr_smile`` on the five
    points, under the market convention starting from the 25-delta solution. The ATM
    and 25-delta quotes are then no longer matched exactly.

Surface (``FxVolSurface``)
    One SABR smile per quoted tenor. Between pillars, total implied variance
    ``sigma^2 tau`` is interpolated linearly in time at fixed forward moneyness
    ``ln(K / F)``; before the first pillar and after the last the volatility at fixed
    moneyness is held flat. A sampled total-variance term-structure monotonicity
    diagnostic is available, but is not a general calendar-arbitrage certificate.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date

import numpy as np
from fi_pricing.arbitrage_checks import CheckResult
from fi_pricing.sabr import (
    SABRParams,
    calibrate_sabr_smile,
    sabr_lognormal_vol,
    sabr_smile_arbitrage_check,
)
from scipy.optimize import brentq, least_squares

from .black import black_price, black_vega
from .conventions import FxPair, Tenor
from .delta import ATM_TYPES, atm_strike, check_delta_type, strike_from_delta
from .market import FxForwardCurve
from .vanna_volga import VannaVolgaPillars

STRANGLE_TYPES = ("market", "smile")


@dataclass(frozen=True)
class SmileConvention:
    """How a currency pair quotes its smile; the defaults are those of EURUSD."""

    delta_type: str = "spot"
    long_delta_type: str = "forward"
    cutoff: str = "1Y"
    premium_adjusted: bool = False
    atm_type: str = "dns"
    strangle: str = "market"

    def __post_init__(self) -> None:
        for dt in (self.delta_type, self.long_delta_type):
            if dt not in ("spot", "forward"):
                raise ValueError("delta types are 'spot' or 'forward'; premium adjustment "
                                 "is set with premium_adjusted")
        Tenor.parse(self.cutoff)
        if self.atm_type not in ATM_TYPES:
            raise ValueError(f"unknown ATM type {self.atm_type!r}; use one of {ATM_TYPES}")
        if self.strangle not in STRANGLE_TYPES:
            raise ValueError(f"unknown strangle type {self.strangle!r}; use one of "
                             f"{STRANGLE_TYPES}")

    def delta_type_for(self, pair: FxPair, trade_date: date, delivery: date) -> str:
        """Delta type of an option delivering on ``delivery``, traded on ``trade_date``."""
        short = delivery <= pair.value_date(trade_date, self.cutoff)
        base = self.delta_type if short else self.long_delta_type
        return base + ("_pa" if self.premium_adjusted else "")


@dataclass(frozen=True)
class DeltaQuotes:
    """ATM volatility, risk reversals and butterflies of one tenor, as decimals."""

    tenor: str
    atm: float
    rr25: float
    bf25: float
    rr10: float | None = None
    bf10: float | None = None

    def __post_init__(self) -> None:
        Tenor.parse(self.tenor)
        if self.atm <= 0.0:
            raise ValueError("the ATM volatility must be positive")
        if (self.rr10 is None) != (self.bf10 is None):
            raise ValueError("the 10-delta wing needs both a risk reversal and a butterfly")

    @property
    def wings(self) -> tuple[tuple[float, float, float], ...]:
        """``(delta, risk reversal, butterfly)`` of each quoted wing."""
        out = [(0.25, self.rr25, self.bf25)]
        if self.rr10 is not None:
            out.append((0.10, self.rr10, self.bf10))
        return tuple(out)


@dataclass(frozen=True)
class SmilePoint:
    """A point of the smile: its label (``"ATM"``, ``"25P"``...), delta, strike and vol."""

    label: str
    delta: float
    strike: float
    vol: float


@dataclass(frozen=True)
class SmileCalibration:
    """SABR fitted to delta quotes, with the error of each quote.

    ``points`` are the smile's ATM and delta points: strikes and volatilities read on
    the fitted smile, each delta strike at its own smile volatility. ``smile_strangles``
    maps each wing's delta to the smile strangle of the fitted smile. Errors are in
    volatility and cover every quoted wing, fitted or not: ``atm_error`` is the smile
    at the ATM strike minus the ATM quote, ``risk_reversal_errors`` the smile's risk
    reversal minus the quote, and ``butterfly_errors`` the error of each butterfly in
    its own convention (for a market strangle, the smile's price of the strangle minus
    its quoted price, divided by its vega). ``rmse`` summarises all of them.
    ``arbitrage`` is fi-pricing's butterfly check of the fitted smile between the
    outermost points.
    """

    forward: float
    tau: float
    base_df: float
    delta_type: str
    atm_type: str
    strangle: str
    sabr: SABRParams
    points: tuple[SmilePoint, ...]
    smile_strangles: dict[float, float]
    atm_error: float
    risk_reversal_errors: dict[float, float]
    butterfly_errors: dict[float, float]
    rmse: float
    fit_ten_delta: bool = False
    arbitrage: CheckResult | None = field(default=None, compare=False)


class Smile:
    """A volatility smile at one expiry, with the delta conventions to read it.

    Subclasses provide ``vol(strike)``; the base class turns it into delta strikes,
    the ATM strike and the Vanna-Volga pillars, all *on the smile*: the strike of a
    given delta is the one whose delta, at the smile's own volatility for that
    strike, is the target.
    """

    forward: float
    tau: float
    base_df: float
    delta_type: str
    atm_type: str

    def vol(self, strike: float) -> float:
        raise NotImplementedError

    def _solve_vol(self, strike_of_vol) -> float:
        """Volatility ``s`` with ``vol(strike_of_vol(s)) = s``."""
        ref = self.vol(self.forward)

        def h(s: float) -> float:
            try:
                strike = strike_of_vol(s)
            except ValueError:  # no strike for this volatility: it is too high
                return -s
            return self.vol(strike) - s

        lo, hi = 0.25 * ref, 4.0 * ref
        while h(lo) <= 0.0:
            lo /= 2.0
            if lo < 1e-6:
                raise ValueError("cannot bracket the smile volatility")
        while h(hi) >= 0.0:
            hi *= 2.0
            if hi > 20.0:
                raise ValueError("cannot bracket the smile volatility")
        return brentq(h, lo, hi, xtol=1e-15, rtol=4.0 * 2.220446049250313e-16, maxiter=200)

    def strike_from_delta(self, delta: float) -> float:
        """Strike of a call (``delta > 0``) or put (``delta < 0``) on the smile."""

        def strike_of(s: float) -> float:
            return strike_from_delta(delta, self.forward, s, self.tau,
                                     delta_type=self.delta_type, base_df=self.base_df)

        return strike_of(self._solve_vol(strike_of))

    def atm_strike(self) -> float:
        """ATM strike on the smile (for a delta-neutral straddle it depends on the vol)."""
        if self.atm_type == "forward":
            return self.forward

        def strike_of(s: float) -> float:
            return atm_strike(self.forward, s, self.tau, atm_type=self.atm_type,
                              delta_type=self.delta_type)

        return strike_of(self._solve_vol(strike_of))

    def vanna_volga_pillars(self, delta: float = 0.25) -> VannaVolgaPillars:
        """The put, ATM and call pillars of the Vanna-Volga method on this smile."""
        kp, ka, kc = self.strike_from_delta(-delta), self.atm_strike(), self.strike_from_delta(delta)
        return VannaVolgaPillars(kp, self.vol(kp), ka, self.vol(ka), kc, self.vol(kc))


@dataclass(frozen=True, eq=False)
class SabrSmile(Smile):
    """SABR smile (lognormal Hagan expansion) with delta conventions."""

    forward: float
    tau: float
    base_df: float
    delta_type: str
    atm_type: str
    sabr: SABRParams

    def vol(self, strike: float) -> float:
        if strike <= 0.0:
            raise ValueError("strike must be positive")
        return sabr_lognormal_vol(self.forward, strike, self.tau, self.sabr)


def _wing_points(forward: float, tau: float, base_df: float, delta_type: str, atm: float,
                 wings: Sequence[tuple[float, float, float]], smile_strangles: Sequence[float],
                 atm_strike_: float) -> list[SmilePoint]:
    points = [SmilePoint("ATM", 0.0, atm_strike_, atm)]
    for (delta, rr, _), bf in zip(wings, smile_strangles, strict=True):
        label = f"{round(delta * 100):d}"
        vc, vp = atm + bf + 0.5 * rr, atm + bf - 0.5 * rr
        if vc <= 0.0 or vp <= 0.0:
            raise ValueError(f"{label}-delta quotes imply a non-positive volatility")
        kc = strike_from_delta(delta, forward, vc, tau, delta_type=delta_type, base_df=base_df)
        kp = strike_from_delta(-delta, forward, vp, tau, delta_type=delta_type, base_df=base_df)
        points += [SmilePoint(label + "C", delta, kc, vc), SmilePoint(label + "P", -delta, kp, vp)]
    points.sort(key=lambda p: p.strike)
    strikes = [p.strike for p in points]
    if any(b <= a for a, b in zip(strikes, strikes[1:], strict=False)):
        raise ValueError("the quotes imply delta strikes out of order: "
                         + ", ".join(f"{p.label} {p.strike:.6f}" for p in points))
    return points


@dataclass(frozen=True)
class _MarketStrangle:
    """A market strangle: its strikes, and its price and vega at its own volatility."""

    call_strike: float
    put_strike: float
    price: float
    vega: float

    @classmethod
    def build(cls, forward: float, tau: float, base_df: float, delta_type: str, atm: float,
              delta: float, bf: float) -> _MarketStrangle:
        vol = atm + bf
        if vol <= 0.0:
            raise ValueError("the market strangle volatility must be positive")
        kc = strike_from_delta(delta, forward, vol, tau, delta_type=delta_type, base_df=base_df)
        kp = strike_from_delta(-delta, forward, vol, tau, delta_type=delta_type, base_df=base_df)
        price = (black_price(forward, kc, tau, vol, is_call=True)
                 + black_price(forward, kp, tau, vol, is_call=False))
        vega = black_vega(forward, kc, tau, vol) + black_vega(forward, kp, tau, vol)
        return cls(kc, kp, price, vega)

    def error(self, smile: Smile) -> float:
        """Smile price minus quoted price, divided by the vega (a volatility error)."""
        f, t = smile.forward, smile.tau
        price = (black_price(f, self.call_strike, t, smile.vol(self.call_strike), is_call=True)
                 + black_price(f, self.put_strike, t, smile.vol(self.put_strike), is_call=False))
        return (price - self.price) / self.vega


def _quote_errors(smile: Smile, atm: float, k_atm: float,
                  wings: Sequence[tuple[float, float, float]], strangle: str,
                  strangles: Sequence[_MarketStrangle]) -> tuple[float, list, list, list]:
    """ATM error, then per wing: risk reversal error, butterfly error, smile point data."""
    rr_errors, bf_errors, wing_points = [], [], []
    for (d, rr, bf), ms in zip(wings, strangles, strict=True):
        kc, kp = smile.strike_from_delta(d), smile.strike_from_delta(-d)
        vc, vp = smile.vol(kc), smile.vol(kp)
        rr_errors.append(vc - vp - rr)
        bf_errors.append(ms.error(smile) if strangle == "market" else 0.5 * (vc + vp) - atm - bf)
        wing_points.append((d, kc, vc, kp, vp))
    return smile.vol(k_atm) - atm, rr_errors, bf_errors, wing_points


def calibrate_smile(
    forward: float,
    tau: float,
    base_df: float,
    *,
    atm: float,
    wings: Sequence[tuple[float, float, float]],
    delta_type: str,
    atm_type: str = "dns",
    strangle: str = "market",
    fit_ten_delta: bool = False,
) -> SmileCalibration:
    """Fit SABR (``beta = 1``) to an ATM volatility and ``(delta, RR, BF)`` wings.

    ``forward`` is the forward to the delivery, ``tau`` the time to expiry and
    ``base_df`` the base-currency discount factor from the spot date to the delivery,
    used by spot deltas. The wings are the 25-delta one and optionally the 10-delta
    one; volatilities are decimals. See the module docstring for ``fit_ten_delta``.
    """
    check_delta_type(delta_type)
    if atm_type not in ATM_TYPES:
        raise ValueError(f"unknown ATM type {atm_type!r}; use one of {ATM_TYPES}")
    if strangle not in STRANGLE_TYPES:
        raise ValueError(f"unknown strangle type {strangle!r}; use one of {STRANGLE_TYPES}")
    if atm <= 0.0:
        raise ValueError("the ATM volatility must be positive")
    wings = sorted(((float(d), float(rr), float(bf)) for d, rr, bf in wings), reverse=True)
    if not wings or wings[0][0] != 0.25:
        raise ValueError("the 25-delta wing is required")
    if any(not 0.0 < d < 0.5 for d, _, _ in wings) or len({d for d, _, _ in wings}) < len(wings):
        raise ValueError("wing deltas must be distinct and strictly between 0 and 0.5")
    k_atm = atm_strike(forward, atm, tau, atm_type=atm_type, delta_type=delta_type)
    last: dict[str, SABRParams | None] = {"params": None}

    def fit(fit_wings, smile_strangles) -> SABRParams:
        pts = _wing_points(forward, tau, base_df, delta_type, atm, fit_wings, smile_strangles,
                           k_atm)
        res = calibrate_sabr_smile(forward, tau, [p.strike for p in pts], [p.vol for p in pts],
                                   beta=1.0, initial=last["params"], check_arbitrage=False)
        last["params"] = res.params
        return res.params

    def smile_of(params: SABRParams) -> SabrSmile:
        return SabrSmile(forward, tau, base_df, delta_type, atm_type, params)

    strangles = [_MarketStrangle.build(forward, tau, base_df, delta_type, atm, d, bf)
                 for d, _, bf in wings]

    fitted = wings if fit_ten_delta else wings[:1]
    if strangle == "smile":
        sabr = fit(fitted, [bf for _, _, bf in fitted])
    else:
        wing25, ms25 = wings[:1], strangles[0]

        def g(bf_s: float) -> float:
            return ms25.error(smile_of(fit(wing25, [bf_s])))

        sabr = fit(wing25, [_solve_increasing(g, wing25[0][2])])
        if len(fitted) > 1:
            def residuals(x: np.ndarray) -> list[float]:
                try:
                    p = SABRParams(float(x[0]), 1.0, float(x[1]), float(x[2]))
                    atm_err, rr_err, bf_err, _ = _quote_errors(smile_of(p), atm, k_atm, wings,
                                                               strangle, strangles)
                except (ValueError, OverflowError):  # the Hagan expansion broke down
                    return [1e6] * (1 + 2 * len(wings))
                return [atm_err, *rr_err, *bf_err]

            sol = least_squares(residuals, [sabr.alpha, sabr.rho, sabr.nu],
                                bounds=([1e-8, -0.995, 0.0], [5.0, 0.995, 5.0]),
                                xtol=1e-15, ftol=1e-15, gtol=1e-15)
            sabr = SABRParams(float(sol.x[0]), 1.0, float(sol.x[1]), float(sol.x[2]))

    smile = smile_of(sabr)
    atm_err, rr_err, bf_err, wing_points = _quote_errors(smile, atm, k_atm, wings, strangle,
                                                         strangles)
    points = [SmilePoint("ATM", 0.0, k_atm, smile.vol(k_atm))]
    for d, kc, vc, kp, vp in wing_points:
        label = f"{round(d * 100):d}"
        points += [SmilePoint(label + "P", -d, kp, vp), SmilePoint(label + "C", d, kc, vc)]
    all_errors = np.array([atm_err, *rr_err, *bf_err])
    return SmileCalibration(
        forward=forward,
        tau=tau,
        base_df=base_df,
        delta_type=delta_type,
        atm_type=atm_type,
        strangle=strangle,
        sabr=sabr,
        points=tuple(sorted(points, key=lambda p: p.strike)),
        smile_strangles={d: 0.5 * (vc + vp) - atm for d, _, vc, _, vp in wing_points},
        atm_error=atm_err,
        risk_reversal_errors=dict(zip((d for d, _, _ in wings), rr_err, strict=True)),
        butterfly_errors=dict(zip((d for d, _, _ in wings), bf_err, strict=True)),
        rmse=float(np.sqrt(np.mean(all_errors ** 2))),
        fit_ten_delta=fit_ten_delta,
        arbitrage=sabr_smile_arbitrage_check(sabr, forward, tau, [p.strike for p in points]),
    )


def _solve_increasing(g, x0: float, step: float = 1e-3) -> float:
    """Root of an increasing function ``g``, bracketed outwards from ``x0``."""
    lo, hi = x0 - step, x0 + step
    width = step
    while g(lo) > 0.0:
        width *= 2.0
        lo = x0 - width
        if width > 0.5:
            raise ValueError("cannot bracket the smile strangle")
    width = step
    while g(hi) < 0.0:
        width *= 2.0
        hi = x0 + width
        if width > 0.5:
            raise ValueError("cannot bracket the smile strangle")
    return brentq(g, lo, hi, xtol=1e-15, rtol=4.0 * 2.220446049250313e-16, maxiter=200)


@dataclass(frozen=True, eq=False)
class FxSmile(SabrSmile):
    """SABR smile of one quoted tenor, with its dates and calibration."""

    pair: FxPair
    valuation_date: date
    expiry: date
    delivery: date
    quotes: DeltaQuotes
    calibration: SmileCalibration

    @classmethod
    def from_quotes(
        cls,
        quotes: DeltaQuotes,
        forward_curve: FxForwardCurve,
        convention: SmileConvention | None = None,
        *,
        fit_ten_delta: bool = False,
    ) -> FxSmile:
        convention = convention or SmileConvention()
        pair, t = forward_curve.pair, forward_curve.valuation_date
        expiry, delivery = pair.option_dates(t, quotes.tenor)
        forward = forward_curve.forward(delivery)
        tau = (expiry - t).days / 365.0
        base_df = forward_curve.base_discount(forward_curve.spot_date, delivery)
        delta_type = convention.delta_type_for(pair, t, delivery)
        cal = calibrate_smile(forward, tau, base_df, atm=quotes.atm, wings=quotes.wings,
                              delta_type=delta_type, atm_type=convention.atm_type,
                              strangle=convention.strangle, fit_ten_delta=fit_ten_delta)
        return cls(forward, tau, base_df, delta_type, convention.atm_type, cal.sabr, pair, t,
                   expiry, delivery, quotes, cal)


@dataclass(frozen=True, eq=False)
class SurfaceSmile(Smile):
    """Smile at any expiry, interpolated from the pillars of an ``FxVolSurface``."""

    forward: float
    tau: float
    base_df: float
    delta_type: str
    atm_type: str
    expiry: date
    delivery: date
    surface: FxVolSurface

    def vol(self, strike: float) -> float:
        if strike <= 0.0:
            raise ValueError("strike must be positive")
        return self.surface.vol_at_moneyness(self.tau, math.log(strike / self.forward))


@dataclass(frozen=True)
class CalendarViolation:
    """Total variance falling between two pillars at a forward moneyness ``ln(K / F)``."""

    tenor_before: str
    tenor_after: str
    moneyness: float
    total_variance_before: float
    total_variance_after: float


@dataclass(frozen=True)
class FxVolSurface:
    """SABR smiles per tenor and the interpolation between them."""

    forward_curve: FxForwardCurve
    smiles: tuple[FxSmile, ...]
    convention: SmileConvention = SmileConvention()

    def __post_init__(self) -> None:
        smiles = tuple(sorted(self.smiles, key=lambda s: s.expiry))
        if not smiles:
            raise ValueError("a surface needs at least one smile")
        if len({s.expiry for s in smiles}) != len(smiles):
            raise ValueError("two smiles share the same expiry")
        for s in smiles:
            if s.pair != self.forward_curve.pair or s.valuation_date != (
                self.forward_curve.valuation_date
            ):
                raise ValueError("every smile must be on the surface's pair and valuation date")
        object.__setattr__(self, "smiles", smiles)

    @classmethod
    def from_quotes(
        cls,
        quotes: Sequence[DeltaQuotes],
        forward_curve: FxForwardCurve,
        convention: SmileConvention | None = None,
        *,
        fit_ten_delta: bool = False,
    ) -> FxVolSurface:
        convention = convention or SmileConvention()
        smiles = tuple(FxSmile.from_quotes(q, forward_curve, convention,
                                           fit_ten_delta=fit_ten_delta) for q in quotes)
        return cls(forward_curve, smiles, convention)

    def vol_at_moneyness(self, tau: float, moneyness: float) -> float:
        """Volatility at time to expiry ``tau`` and forward moneyness ``ln(K / F)``."""
        if tau <= 0.0:
            raise ValueError("time to expiry must be positive")
        smiles = self.smiles

        def pillar_vol(s: FxSmile) -> float:
            return s.vol(s.forward * math.exp(moneyness))

        if tau <= smiles[0].tau:
            return pillar_vol(smiles[0])
        if tau >= smiles[-1].tau:
            return pillar_vol(smiles[-1])
        i = int(np.searchsorted([s.tau for s in smiles], tau))
        a, b = smiles[i - 1], smiles[i]
        wa, wb = pillar_vol(a) ** 2 * a.tau, pillar_vol(b) ** 2 * b.tau
        w = wa + (wb - wa) * (tau - a.tau) / (b.tau - a.tau)
        return math.sqrt(w / tau)

    def smile(self, expiry: date, delivery: date | None = None) -> Smile:
        """Smile of an option expiring on ``expiry`` and delivering on ``delivery``.

        The delivery defaults to the spot date of the expiry. At a pillar's dates the
        pillar's own SABR smile is returned.
        """
        fc = self.forward_curve
        pair, t = fc.pair, fc.valuation_date
        if expiry <= t:
            raise ValueError("the expiry must be after the valuation date")
        delivery = delivery or pair.spot_date(expiry)
        for s in self.smiles:
            if s.expiry == expiry and s.delivery == delivery:
                return s
        return SurfaceSmile(
            forward=fc.forward(delivery),
            tau=(expiry - t).days / 365.0,
            base_df=fc.base_discount(fc.spot_date, delivery),
            delta_type=self.convention.delta_type_for(pair, t, delivery),
            atm_type=self.convention.atm_type,
            expiry=expiry,
            delivery=delivery,
            surface=self,
        )

    def vol(self, expiry: date, strike: float, delivery: date | None = None) -> float:
        return self.smile(expiry, delivery).vol(strike)

    def total_variance_term_structure_violations(
        self, n: int = 41, tolerance: float = 0.0
    ) -> list[CalendarViolation]:
        """Total variance decrease on a sampled *fixed forward-moneyness* grid.

        This is only a term-structure diagnostic; it is NOT a general absence-of-
        calendar-arbitrage certificate. The grid is approximately 10-delta wings of
        the later pillar. Neither the forward-level dependence nor calendar-spread
        option price bounds are fully checked here.
        """
        out = []
        for a, b in zip(self.smiles, self.smiles[1:], strict=False):
            sd = b.vol(b.forward) * math.sqrt(b.tau)
            edge = 1.2816 * sd + 0.5 * sd * sd  # about the 10-delta strikes
            for k in np.linspace(-edge, edge, n):
                wa = a.vol(a.forward * math.exp(k)) ** 2 * a.tau
                wb = b.vol(b.forward * math.exp(k)) ** 2 * b.tau
                if wb < wa - tolerance:
                    out.append(CalendarViolation(a.quotes.tenor, b.quotes.tenor, float(k), wa, wb))
        return out

    def calendar_violations(self, n: int = 41, tolerance: float = 0.0) -> list[CalendarViolation]:
        """Backward-compatible alias; see ``total_variance_term_structure_violations``.

        Despite the historical name this is NOT a complete arbitrage check.
        """
        return self.total_variance_term_structure_violations(n=n, tolerance=tolerance)
