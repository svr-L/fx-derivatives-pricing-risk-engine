"""Delta conventions of FX options: deltas, strikes from deltas and ATM strikes.

Everything is expressed with the forward ``F`` to the delivery date, the Black
volatility ``vol`` over ``tau``, the time to expiry (ACT/365F), and ``base_df``, the
base-currency discount factor from the spot date to the delivery date, which turns a
forward delta into a spot delta. Deltas are signed: positive for calls, negative for
puts. With ``s = vol sqrt(tau)``, ``d1 = ln(F / K) / s + s / 2`` and ``d2 = d1 - s``:

    delta type      delta                           quoted by
    "forward"       phi N(phi d1)                    EURUSD beyond one year
    "spot"          base_df phi N(phi d1)            EURUSD up to one year
    "forward_pa"    phi (K / F) N(phi d2)            USDJPY beyond one year
    "spot_pa"       base_df phi (K / F) N(phi d2)    USDJPY up to one year

The premium-adjusted ("_pa") deltas are quoted by pairs whose premium is paid in the
base currency: the hedge is reduced by the premium, ``delta_pa = delta - premium / S``
for spot deltas with the premium per unit of base notional in quote currency.

Strike from delta
    Without premium adjustment the inversion is in closed form. With it there is no
    closed form, and the call delta is not monotonic in the strike: it rises from zero,
    peaks at the strike where ``s N(d2) = n(d2)`` and falls back to zero, so a call
    delta below the peak has two strikes. The market convention is the strike above the
    peak, which lies between the peak and the strike of the same delta without
    adjustment; QuantLib's ``BlackDeltaCalculator`` makes the same choice. A
    premium-adjusted put delta is monotonic in the strike, and its strike lies below
    the one without adjustment.

ATM strikes
    ``"dns"`` (delta-neutral straddle) is the strike at which the call and put deltas
    cancel: ``F exp(s^2 / 2)`` without premium adjustment and ``F exp(-s^2 / 2)`` with
    it. ``"forward"`` is the forward itself.
"""

from __future__ import annotations

import math

from scipy.optimize import brentq
from scipy.special import ndtr, ndtri

DELTA_TYPES = ("spot", "forward", "spot_pa", "forward_pa")
ATM_TYPES = ("dns", "forward")

_SQRT_2PI = math.sqrt(2.0 * math.pi)


def check_delta_type(delta_type: str) -> str:
    if delta_type not in DELTA_TYPES:
        raise ValueError(f"unknown delta type {delta_type!r}; use one of {DELTA_TYPES}")
    return delta_type


def is_premium_adjusted(delta_type: str) -> bool:
    return check_delta_type(delta_type).endswith("_pa")


def is_spot_delta(delta_type: str) -> bool:
    return check_delta_type(delta_type).startswith("spot")


def _stdev(forward: float, vol: float, tau: float) -> float:
    if forward <= 0.0:
        raise ValueError("forward must be positive")
    if vol <= 0.0 or tau <= 0.0:
        raise ValueError("deltas need a positive volatility and time to expiry")
    return vol * math.sqrt(tau)


def _scale(delta_type: str, base_df: float | None) -> float:
    if not is_spot_delta(delta_type):
        return 1.0
    if base_df is None or base_df <= 0.0:
        raise ValueError(f"{delta_type!r} deltas need a positive base_df")
    return base_df


def delta_from_strike(
    strike: float,
    forward: float,
    vol: float,
    tau: float,
    *,
    is_call: bool,
    delta_type: str,
    base_df: float | None = None,
) -> float:
    """Delta of a call or put struck at ``strike``, in the convention ``delta_type``."""
    s = _stdev(forward, vol, tau)
    scale = _scale(delta_type, base_df)
    if strike <= 0.0:
        raise ValueError("strike must be positive")
    phi = 1.0 if is_call else -1.0
    d1 = math.log(forward / strike) / s + 0.5 * s
    if is_premium_adjusted(delta_type):
        return scale * phi * (strike / forward) * float(ndtr(phi * (d1 - s)))
    return scale * phi * float(ndtr(phi * d1))


def _plain_strike(x: float, forward: float, s: float) -> float:
    """Strike of forward delta ``x`` (signed) without premium adjustment."""
    phi = 1.0 if x > 0.0 else -1.0
    d1 = phi * float(ndtri(abs(x)))
    return forward * math.exp(-d1 * s + 0.5 * s * s)


def premium_adjusted_peak(forward: float, vol: float, tau: float) -> tuple[float, float]:
    """``(strike, forward delta)`` at the peak of the premium-adjusted call delta.

    The peak solves ``s N(d2) = n(d2)``; the function of ``d2`` on the left is
    increasing for ``d2 > -s`` and negative at ``d2 = -s``, so the root is bracketed.
    """
    s = _stdev(forward, vol, tau)

    def g(d2: float) -> float:
        return s * float(ndtr(d2)) - math.exp(-0.5 * d2 * d2) / _SQRT_2PI

    d2 = brentq(g, -s, max(40.0, s), xtol=1e-15, rtol=4.0 * 2.220446049250313e-16, maxiter=200)
    strike = forward * math.exp(-d2 * s - 0.5 * s * s)
    return strike, (strike / forward) * float(ndtr(d2))


def strike_from_delta(
    delta: float,
    forward: float,
    vol: float,
    tau: float,
    *,
    delta_type: str,
    base_df: float | None = None,
) -> float:
    """Strike whose delta, in the convention ``delta_type``, is ``delta``.

    The sign of ``delta`` selects the option: positive for a call, negative for a put.
    """
    s = _stdev(forward, vol, tau)
    scale = _scale(delta_type, base_df)
    if delta == 0.0 or not math.isfinite(delta):
        raise ValueError("delta must be a non-zero number")
    x = delta / scale  # the same delta in forward terms
    if not is_premium_adjusted(delta_type):
        if abs(x) >= 1.0:
            raise ValueError(f"delta {delta} is out of range for {delta_type!r} deltas")
        return _plain_strike(x, forward, s)

    def f(strike: float) -> float:
        phi = 1.0 if x > 0.0 else -1.0
        d2 = math.log(forward / strike) / s - 0.5 * s
        return phi * (strike / forward) * float(ndtr(phi * d2)) - x

    tol = dict(xtol=1e-15 * forward, rtol=4.0 * 2.220446049250313e-16, maxiter=500)
    if x < 0.0:
        right = _plain_strike(x, forward, s) if x > -1.0 else forward * math.exp(0.5 * s * s)
        while f(right) > 0.0:  # |x| >= 1 has no unadjusted strike: widen to the right
            right *= 2.0
        left = forward * math.exp(-40.0 * s - 0.5 * s * s)
        return brentq(f, left, right, **tol)
    if x >= 1.0:
        raise ValueError(f"delta {delta} is out of range for {delta_type!r} deltas")
    peak_strike, peak_delta = premium_adjusted_peak(forward, vol, tau)
    if x > peak_delta:
        raise ValueError(
            f"premium-adjusted call delta {delta} is above its maximum {peak_delta * scale:.6f}"
        )
    right = _plain_strike(x, forward, s)
    if x == peak_delta:
        return peak_strike
    return brentq(f, peak_strike, right, **tol)


def atm_strike(
    forward: float,
    vol: float,
    tau: float,
    *,
    atm_type: str = "dns",
    delta_type: str = "spot",
) -> float:
    """ATM strike: delta-neutral straddle (``"dns"``) or the forward (``"forward"``)."""
    if atm_type == "forward":
        if forward <= 0.0:
            raise ValueError("forward must be positive")
        return forward
    if atm_type != "dns":
        raise ValueError(f"unknown ATM type {atm_type!r}; use one of {ATM_TYPES}")
    s = _stdev(forward, vol, tau)
    sign = -1.0 if is_premium_adjusted(delta_type) else 1.0
    return forward * math.exp(sign * 0.5 * s * s)
