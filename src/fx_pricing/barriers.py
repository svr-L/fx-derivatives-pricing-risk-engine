"""Black-Scholes prices of FX barrier and touch options under continuous monitoring.

The closed forms are those of Reiner and Rubinstein (1991), in the arrangement of
Haug's *Complete Guide to Option Pricing Formulas* that QuantLib's
``AnalyticBarrierEngine`` and ``AnalyticDigitalAmericanEngine`` also follow.

Inputs
    The low-level functions take the spot ``S``, the time to expiry ``tau``
    (ACT/365F) and two discount factors: ``domestic_df``, the quote-currency discount
    factor from the spot date to the delivery date, and ``foreign_df``, the
    base-currency one. They define the constant rates of the model,

        r_d = -ln(domestic_df) / tau,     r_f = -ln(foreign_df) / tau,

    so that ``S foreign_df / domestic_df`` is the forward to the delivery date and
    discounting with ``domestic_df`` gives the premium paid on the spot date. An
    option whose barrier is never reached therefore prices exactly as the
    Garman-Kohlhagen premium of ``fx_pricing.options``. Two approximations remain, both
    standard: the spot drifts at the constant rate ``r_d - r_f`` up to the expiry, and
    payments made when the barrier is hit (rebates of knock-out options and one-touch
    options paid at hit) are discounted at the constant rate ``r_d``.

Barrier options
    ``barrier_type`` is one of ``"down_in"``, ``"down_out"``, ``"up_in"``, ``"up_out"``.
    A rebate is paid at the hit by knock-out options and at the delivery by knock-in
    options that never knock in. A spot already beyond the barrier is an error: the
    option has knocked in or out and is no longer a barrier option.

Touch options
    A one-touch pays a fixed amount of quote currency if the spot touches the barrier
    before the expiry, either at the hit or at the delivery; a no-touch pays it at the
    delivery if the barrier is never touched. Prices are per unit of payout.

Greeks
    ``barrier_greeks`` and ``touch_greeks`` return the price with its delta, gamma, vega,
    vanna and volga, differentiated exactly through the closed forms (``_jet``), not by
    bumping. Products of large powers ``(H/S)^p`` and small normal probabilities are
    evaluated in logarithms, which keeps full accuracy at low volatilities and long
    expiries where the powers overflow.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

from fi_pricing.options import black76_forward_premium

from . import _jet as j
from ._jet import Jet
from .conventions import FxPair, Tenor
from .market import FxForwardCurve

BARRIER_TYPES = ("down_in", "down_out", "up_in", "up_out")
DIRECTIONS = ("up", "down")
TOUCH_KINDS = ("one_touch", "no_touch")


def _check_barrier_type(barrier_type: str) -> str:
    if barrier_type not in BARRIER_TYPES:
        raise ValueError(f"unknown barrier type {barrier_type!r}; use one of {BARRIER_TYPES}")
    return barrier_type


def _check_direction(direction: str) -> str:
    if direction not in DIRECTIONS:
        raise ValueError(f"unknown direction {direction!r}; use 'up' or 'down'")
    return direction


def is_touched(spot: float, barrier: float, direction: str) -> bool:
    """True when ``spot`` is on or beyond the barrier (QuantLib's ``triggered``)."""
    return spot >= barrier if _check_direction(direction) == "up" else spot <= barrier


@dataclass(frozen=True)
class Greeks:
    """A Black-Scholes price with its exact spot and volatility derivatives."""

    price: float
    delta: float
    gamma: float
    vega: float
    vanna: float
    volga: float

    @classmethod
    def from_jet(cls, a: Jet | float) -> Greeks:
        if not isinstance(a, Jet):
            return cls(float(a), 0.0, 0.0, 0.0, 0.0, 0.0)
        return cls(a.v, a.x, a.xx, a.y, a.xy, a.yy)


@dataclass(frozen=True)
class _Params:
    """The constants of a closed form: time, discount factors and continuous rates."""

    tau: float
    domestic_df: float
    foreign_df: float

    def __post_init__(self) -> None:
        if self.tau <= 0.0:
            raise ValueError("the closed forms need a positive time to expiry")
        if self.domestic_df <= 0.0 or self.foreign_df <= 0.0:
            raise ValueError("discount factors must be positive")

    @property
    def r_d(self) -> float:
        return -math.log(self.domestic_df) / self.tau

    @property
    def r_f(self) -> float:
        return -math.log(self.foreign_df) / self.tau


def _check_inputs(spot: float, vol: float) -> None:
    if spot <= 0.0:
        raise ValueError("spot must be positive")
    if vol <= 0.0:
        raise ValueError("volatility must be positive")


def _power_cdf(log_ratio, power, x):
    """``exp(power * log_ratio) * N(x)``, computed in logs so that it cannot overflow."""
    return j.exp(power * log_ratio + j.log_ncdf(x))


def _mu(c: _Params, vol):
    """``(r_d - r_f) / vol^2 - 1/2``: the drift of ``ln S`` in units of variance."""
    return (c.r_d - c.r_f) / (vol * vol) - 0.5


def _barrier(spot, vol, c: _Params, strike: float, barrier: float, phi: float,
             barrier_type: str, rebate: float):
    """Reiner-Rubinstein closed form; ``spot`` and ``vol`` may be jets."""
    s = vol * math.sqrt(c.tau)
    mu = _mu(c, vol)
    dd, fd = c.domestic_df, c.foreign_df
    log_hs = j.log(barrier / spot)
    log_sk = j.log(spot / strike)
    mu_s = (1.0 + mu) * s

    def a(p: float):
        x1 = log_sk / s + mu_s
        return p * (spot * fd * j.ncdf(p * x1) - strike * dd * j.ncdf(p * (x1 - s)))

    def b(p: float):
        x2 = -log_hs / s + mu_s
        return p * (spot * fd * j.ncdf(p * x2) - strike * dd * j.ncdf(p * (x2 - s)))

    def c_(eta: float, p: float):
        y1 = (2.0 * log_hs + log_sk) / s + mu_s
        return p * (spot * fd * _power_cdf(log_hs, 2.0 * mu + 2.0, eta * y1)
                    - strike * dd * _power_cdf(log_hs, 2.0 * mu, eta * (y1 - s)))

    def d(eta: float, p: float):
        y2 = log_hs / s + mu_s
        return p * (spot * fd * _power_cdf(log_hs, 2.0 * mu + 2.0, eta * y2)
                    - strike * dd * _power_cdf(log_hs, 2.0 * mu, eta * (y2 - s)))

    def e(eta: float):  # rebate at the delivery if never knocked in
        if rebate == 0.0:
            return 0.0
        x2 = -log_hs / s + mu_s
        y2 = log_hs / s + mu_s
        return rebate * dd * (j.ncdf(eta * (x2 - s))
                              - _power_cdf(log_hs, 2.0 * mu, eta * (y2 - s)))

    def f(eta: float):  # rebate at the hit
        if rebate == 0.0:
            return 0.0
        return rebate * _pay_at_hit(spot, vol, c, barrier, eta)

    k_above = strike >= barrier
    if phi > 0.0:
        if barrier_type == "down_in":
            return c_(1, 1) + e(1) if k_above else a(1) - b(1) + d(1, 1) + e(1)
        if barrier_type == "up_in":
            return a(1) + e(-1) if k_above else b(1) - c_(-1, 1) + d(-1, 1) + e(-1)
        if barrier_type == "down_out":
            return a(1) - c_(1, 1) + f(1) if k_above else b(1) - d(1, 1) + f(1)
        return f(-1) if k_above else a(1) - b(1) + c_(-1, 1) - d(-1, 1) + f(-1)
    if barrier_type == "down_in":
        return b(-1) - c_(1, -1) + d(1, -1) + e(1) if k_above else a(-1) + e(1)
    if barrier_type == "up_in":
        return a(-1) - b(-1) + d(-1, -1) + e(-1) if k_above else c_(-1, -1) + e(-1)
    if barrier_type == "down_out":
        return a(-1) - b(-1) + c_(1, -1) - d(1, -1) + f(1) if k_above else f(1)
    return b(-1) - d(-1, -1) + f(-1) if k_above else a(-1) - c_(-1, -1) + f(-1)


def _pay_at_hit(spot, vol, c: _Params, barrier: float, eta: float):
    """Value of one unit of quote currency paid when the barrier is first hit.

    ``eta`` is +1 for a barrier below the spot and -1 for one above it.
    """
    s = vol * math.sqrt(c.tau)
    mu = _mu(c, vol)
    disc = mu * mu + 2.0 * c.r_d / (vol * vol)
    if j.value(disc) < 0.0:
        raise ValueError(
            "payments at the hit are not supported when the domestic rate is below "
            "-(mu vol)^2 / 2: the closed form has no real solution"
        )
    lam = j.sqrt(disc)
    log_hs = j.log(barrier / spot)
    z = log_hs / s + lam * s
    return (_power_cdf(log_hs, mu + lam, eta * z)
            + _power_cdf(log_hs, mu - lam, eta * (z - 2.0 * lam * s)))


def _touch_terms(spot, vol, c: _Params, barrier: float, direction: str):
    """``(N(eta a), (H/S)^(2 mu) N(eta b))``, whose sum is the touch probability."""
    s = vol * math.sqrt(c.tau)
    mu = _mu(c, vol)
    log_hs = j.log(barrier / spot)
    eta = -1.0 if direction == "up" else 1.0
    return (log_hs / s - mu * s) * eta, _power_cdf(log_hs, 2.0 * mu, eta * (log_hs / s + mu * s))


def _touch_probability(spot, vol, c: _Params, barrier: float, direction: str):
    first, second = _touch_terms(spot, vol, c, barrier, direction)
    return j.ncdf(first) + second


def _no_touch(spot, vol, c: _Params, barrier: float, direction: str):
    # 1 - P(touch), written without the cancellation of 1 - N(.)
    first, second = _touch_terms(spot, vol, c, barrier, direction)
    return c.domestic_df * (j.ncdf(-first) - second)


def _one_touch(spot, vol, c: _Params, barrier: float, direction: str, pay_at_hit: bool):
    if pay_at_hit:
        return _pay_at_hit(spot, vol, c, barrier, -1.0 if direction == "up" else 1.0)
    return c.domestic_df * _touch_probability(spot, vol, c, barrier, direction)


def _barrier_args(spot, strike, barrier, rebate, barrier_type):
    _check_barrier_type(barrier_type)
    if strike <= 0.0 or barrier <= 0.0:
        raise ValueError("strike and barrier must be positive")
    if rebate < 0.0:
        raise ValueError("rebate must be non-negative")
    direction = "up" if barrier_type.startswith("up") else "down"
    if is_touched(spot, barrier, direction):
        raise ValueError(
            f"the spot {spot} is already beyond the {direction} barrier {barrier}: "
            "the option has knocked in or out"
        )


def barrier_price(
    spot: float,
    strike: float,
    barrier: float,
    tau: float,
    domestic_df: float,
    foreign_df: float,
    vol: float,
    *,
    is_call: bool,
    barrier_type: str,
    rebate: float = 0.0,
) -> float:
    """Premium of a single-barrier option per unit of base notional, in quote currency.

    With ``tau = 0`` the option is worth its discounted intrinsic value (knock-out) or
    the discounted rebate (knock-in), the barrier not having been touched.
    """
    _barrier_args(spot, strike, barrier, rebate, barrier_type)
    phi = 1.0 if is_call else -1.0
    if tau == 0.0:
        if domestic_df <= 0.0:
            raise ValueError("discount factors must be positive")
        if barrier_type.endswith("out"):
            return domestic_df * max(phi * (spot - strike), 0.0)
        return domestic_df * rebate
    _check_inputs(spot, vol)
    c = _Params(tau, domestic_df, foreign_df)
    return float(_barrier(spot, vol, c, strike, barrier, phi, barrier_type, rebate))


def barrier_greeks(
    spot: float,
    strike: float,
    barrier: float,
    tau: float,
    domestic_df: float,
    foreign_df: float,
    vol: float,
    *,
    is_call: bool,
    barrier_type: str,
    rebate: float = 0.0,
) -> Greeks:
    """``barrier_price`` with its exact delta, gamma, vega, vanna and volga."""
    _barrier_args(spot, strike, barrier, rebate, barrier_type)
    _check_inputs(spot, vol)
    c = _Params(tau, domestic_df, foreign_df)
    return Greeks.from_jet(_barrier(Jet.first(spot), Jet.second(vol), c, strike, barrier,
                                    1.0 if is_call else -1.0, barrier_type, rebate))


def vanilla_price(
    spot: float,
    strike: float,
    tau: float,
    domestic_df: float,
    foreign_df: float,
    vol: float,
    *,
    is_call: bool,
) -> float:
    """Garman-Kohlhagen premium in the same inputs as ``barrier_price``."""
    phi = 1 if is_call else -1
    if tau == 0.0:
        return domestic_df * max(phi * (spot - strike), 0.0)
    _check_inputs(spot, vol)
    c = _Params(tau, domestic_df, foreign_df)
    forward = spot * foreign_df / domestic_df
    return c.domestic_df * black76_forward_premium(forward, strike, tau, vol, phi)


def _touch_args(spot: float, barrier: float, direction: str) -> None:
    if barrier <= 0.0:
        raise ValueError("barrier must be positive")
    if is_touched(spot, barrier, direction):
        raise ValueError(f"the spot {spot} is already beyond the {direction} barrier {barrier}")


def touch_probability(
    spot: float,
    barrier: float,
    tau: float,
    domestic_df: float,
    foreign_df: float,
    vol: float,
    *,
    direction: str,
) -> float:
    """Risk-neutral probability, in the quote-currency measure, of touching the barrier.

    ``direction`` says where the barrier is: ``"up"`` above the spot, ``"down"``
    below it.
    """
    _touch_args(spot, barrier, direction)
    if tau == 0.0:
        return 0.0
    _check_inputs(spot, vol)
    c = _Params(tau, domestic_df, foreign_df)
    return float(_touch_probability(spot, vol, c, barrier, direction))


def no_touch_price(
    spot: float,
    barrier: float,
    tau: float,
    domestic_df: float,
    foreign_df: float,
    vol: float,
    *,
    direction: str,
) -> float:
    """Premium of one unit of quote currency paid at the delivery if never touched."""
    _touch_args(spot, barrier, direction)
    if tau == 0.0:
        return domestic_df
    _check_inputs(spot, vol)
    c = _Params(tau, domestic_df, foreign_df)
    return float(_no_touch(spot, vol, c, barrier, direction))


def one_touch_price(
    spot: float,
    barrier: float,
    tau: float,
    domestic_df: float,
    foreign_df: float,
    vol: float,
    *,
    direction: str,
    pay_at_hit: bool = False,
) -> float:
    """Premium of one unit of quote currency paid if the barrier is touched.

    Paid at the delivery by default, or when the barrier is hit with ``pay_at_hit``.
    """
    _touch_args(spot, barrier, direction)
    if tau == 0.0:
        return 0.0
    _check_inputs(spot, vol)
    c = _Params(tau, domestic_df, foreign_df)
    return float(_one_touch(spot, vol, c, barrier, direction, pay_at_hit))


def touch_greeks(
    spot: float,
    barrier: float,
    tau: float,
    domestic_df: float,
    foreign_df: float,
    vol: float,
    *,
    direction: str,
    kind: str = "one_touch",
    pay_at_hit: bool = False,
) -> Greeks:
    """Price and exact greeks of a one-touch or no-touch per unit of payout."""
    _touch_args(spot, barrier, direction)
    if kind not in TOUCH_KINDS:
        raise ValueError(f"unknown touch kind {kind!r}; use one of {TOUCH_KINDS}")
    if pay_at_hit and kind == "no_touch":
        raise ValueError("a no-touch can only pay at the delivery")
    _check_inputs(spot, vol)
    c = _Params(tau, domestic_df, foreign_df)
    x, y = Jet.first(spot), Jet.second(vol)
    if kind == "no_touch":
        return Greeks.from_jet(_no_touch(x, y, c, barrier, direction))
    return Greeks.from_jet(_one_touch(x, y, c, barrier, direction, pay_at_hit))


# --------------------------------------------------------------------------- dated trades


@dataclass(frozen=True)
class FxBarrierOption:
    """Single-barrier call or put on the base currency, monitored continuously.

    ``rebate`` is an amount of quote currency per unit of base notional, paid at the
    hit by knock-out options and at the delivery by knock-in options that never knock
    in.
    """

    pair: FxPair
    strike: float
    barrier: float
    barrier_type: str
    expiry: date
    delivery: date
    is_call: bool = True
    notional: float = 1.0
    rebate: float = 0.0

    def __post_init__(self) -> None:
        _check_barrier_type(self.barrier_type)
        if self.strike <= 0.0 or self.barrier <= 0.0:
            raise ValueError("strike and barrier must be positive")
        if self.notional <= 0.0:
            raise ValueError("notional must be positive")
        if self.rebate < 0.0:
            raise ValueError("rebate must be non-negative")
        if self.delivery < self.expiry:
            raise ValueError("delivery must be on or after the expiry")

    @property
    def direction(self) -> str:
        return "up" if self.barrier_type.startswith("up") else "down"

    @property
    def knock_in(self) -> bool:
        return self.barrier_type.endswith("in")

    @classmethod
    def from_tenor(
        cls,
        pair: FxPair,
        trade_date: date,
        tenor: str | Tenor,
        strike: float,
        barrier: float,
        barrier_type: str,
        *,
        is_call: bool = True,
        notional: float = 1.0,
        rebate: float = 0.0,
    ) -> FxBarrierOption:
        expiry, delivery = pair.option_dates(trade_date, tenor)
        return cls(pair, strike, barrier, barrier_type, expiry, delivery, is_call, notional,
                   rebate)


@dataclass(frozen=True)
class FxTouchOption:
    """One-touch or no-touch paying ``payout`` units of quote currency.

    A no-touch pays at the delivery if the spot never touches the barrier before the
    expiry. A one-touch pays if it does, at the delivery or, with ``pay_at_hit``, on
    the day of the hit.
    """

    pair: FxPair
    barrier: float
    direction: str
    expiry: date
    delivery: date
    kind: str = "one_touch"
    payout: float = 1.0
    pay_at_hit: bool = False

    def __post_init__(self) -> None:
        _check_direction(self.direction)
        if self.kind not in TOUCH_KINDS:
            raise ValueError(f"unknown touch kind {self.kind!r}; use one of {TOUCH_KINDS}")
        if self.barrier <= 0.0:
            raise ValueError("barrier must be positive")
        if self.payout <= 0.0:
            raise ValueError("payout must be positive")
        if self.pay_at_hit and self.kind == "no_touch":
            raise ValueError("a no-touch can only pay at the delivery")
        if self.delivery < self.expiry:
            raise ValueError("delivery must be on or after the expiry")

    @classmethod
    def from_tenor(
        cls,
        pair: FxPair,
        trade_date: date,
        tenor: str | Tenor,
        barrier: float,
        direction: str,
        *,
        kind: str = "one_touch",
        payout: float = 1.0,
        pay_at_hit: bool = False,
    ) -> FxTouchOption:
        expiry, delivery = pair.option_dates(trade_date, tenor)
        return cls(pair, barrier, direction, expiry, delivery, kind, payout, pay_at_hit)


@dataclass(frozen=True)
class ModelInputs:
    """The no-lag inputs of a dated trade: see the module docstring."""

    spot: float
    tau: float
    domestic_df: float
    foreign_df: float
    forward: float
    spot_date_df: float  # quote-currency discount factor from today to the spot date


def model_inputs(expiry: date, delivery: date, forward_curve: FxForwardCurve) -> ModelInputs:
    """Map the expiry, the delivery and the market to the closed forms' inputs."""
    t = forward_curve.valuation_date
    if expiry < t:
        raise ValueError("the option has already expired")
    s = forward_curve.spot_date
    return ModelInputs(
        spot=forward_curve.spot,
        tau=(expiry - t).days / 365.0,
        domestic_df=forward_curve.quote_discount(s, delivery),
        foreign_df=forward_curve.base_discount(s, delivery),
        forward=forward_curve.forward(delivery),
        spot_date_df=forward_curve.quote_curve.df(s, t),
    )


@dataclass(frozen=True)
class BarrierResult:
    """Black-Scholes price of a dated barrier option.

    ``premium`` is paid on the spot date and ``pv`` is its value today, both in quote
    currency for the whole notional. ``delta``, ``gamma`` and ``vega`` are derivatives
    of the premium with respect to the spot rate and the volatility.
    """

    premium: float
    pv: float
    vanilla_premium: float
    touch_probability: float
    delta: float
    gamma: float
    vega: float
    forward: float
    vol_time: float


@dataclass(frozen=True)
class TouchResult:
    """Black-Scholes price of a dated touch option; see ``BarrierResult``."""

    premium: float
    pv: float
    touch_probability: float
    delta: float
    gamma: float
    vega: float
    forward: float
    vol_time: float


def _check_pair(option_pair: FxPair, forward_curve: FxForwardCurve) -> None:
    if option_pair != forward_curve.pair:
        raise ValueError("the option and the forward curve are on different pairs")


def black_scholes_barrier(
    option: FxBarrierOption, forward_curve: FxForwardCurve, vol: float
) -> BarrierResult:
    """Price ``option`` at a single Black volatility; the premium is paid on the spot date."""
    _check_pair(option.pair, forward_curve)
    x = model_inputs(option.expiry, option.delivery, forward_curve)
    n = option.notional
    vanilla = n * vanilla_price(x.spot, option.strike, x.tau, x.domestic_df, x.foreign_df, vol,
                                is_call=option.is_call)
    if x.tau == 0.0:
        premium = n * barrier_price(x.spot, option.strike, option.barrier, 0.0, x.domestic_df,
                                    x.foreign_df, vol, is_call=option.is_call,
                                    barrier_type=option.barrier_type, rebate=option.rebate)
        return BarrierResult(premium, premium * x.spot_date_df, vanilla, 0.0, 0.0, 0.0, 0.0,
                             x.forward, 0.0)
    g = barrier_greeks(x.spot, option.strike, option.barrier, x.tau, x.domestic_df,
                       x.foreign_df, vol, is_call=option.is_call,
                       barrier_type=option.barrier_type, rebate=option.rebate)
    p_touch = touch_probability(x.spot, option.barrier, x.tau, x.domestic_df, x.foreign_df,
                                vol, direction=option.direction)
    return BarrierResult(n * g.price, n * g.price * x.spot_date_df, vanilla, p_touch,
                         n * g.delta, n * g.gamma, n * g.vega, x.forward, x.tau)


def black_scholes_touch(
    option: FxTouchOption, forward_curve: FxForwardCurve, vol: float
) -> TouchResult:
    """Price a one-touch or no-touch at a single Black volatility."""
    _check_pair(option.pair, forward_curve)
    x = model_inputs(option.expiry, option.delivery, forward_curve)
    args = (x.spot, option.barrier, x.tau, x.domestic_df, x.foreign_df, vol)
    n = option.payout
    if x.tau == 0.0:
        unit = (no_touch_price(*args, direction=option.direction) if option.kind == "no_touch"
                else 0.0)
        return TouchResult(n * unit, n * unit * x.spot_date_df, 0.0, 0.0, 0.0, 0.0, x.forward,
                           0.0)
    g = touch_greeks(*args, direction=option.direction, kind=option.kind,
                     pay_at_hit=option.pay_at_hit)
    p_touch = touch_probability(*args, direction=option.direction)
    return TouchResult(n * g.price, n * g.price * x.spot_date_df, p_touch, n * g.delta,
                       n * g.gamma, n * g.vega, x.forward, x.tau)
