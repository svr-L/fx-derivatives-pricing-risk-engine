"""Black-76 helpers on the forward: undiscounted price, vega and implied volatility."""

from __future__ import annotations

import math

from fi_pricing.options import black76_forward_premium
from scipy.optimize import brentq
from scipy.special import ndtr


def black_price(forward: float, strike: float, tau: float, vol: float, *, is_call: bool) -> float:
    """Undiscounted Black-76 price of a call or put on ``forward``."""
    return black76_forward_premium(forward, strike, tau, vol, 1 if is_call else -1)


def black_vega(forward: float, strike: float, tau: float, vol: float) -> float:
    """Undiscounted vega ``F n(d1) sqrt(tau)``, the same for calls and puts."""
    s = vol * math.sqrt(tau)
    d1 = math.log(forward / strike) / s + 0.5 * s
    return forward * math.exp(-0.5 * d1 * d1) / math.sqrt(2.0 * math.pi) * math.sqrt(tau)


def black_implied_vol(
    price: float, forward: float, strike: float, tau: float, *, is_call: bool
) -> float:
    """Black volatility of an undiscounted call or put price.

    The out-of-the-money option is inverted, after put-call parity if needed, so that
    the intrinsic value never swamps the time value.
    """
    if forward <= 0.0 or strike <= 0.0 or tau <= 0.0:
        raise ValueError("forward, strike and time to expiry must be positive")
    otm_call = strike >= forward
    target = price if is_call == otm_call else price - (1.0 if is_call else -1.0) * (
        forward - strike
    )
    upper = forward if otm_call else strike
    if not 0.0 < target < upper:
        raise ValueError(
            f"price {price} at strike {strike} is outside the no-arbitrage bounds of a "
            "Black price"
        )
    log_m = math.log(forward / strike)

    def otm(s: float) -> float:
        d1 = log_m / s + 0.5 * s
        if otm_call:
            return forward * ndtr(d1) - strike * ndtr(d1 - s)
        return strike * ndtr(s - d1) - forward * ndtr(-d1)

    hi = 1.0
    while otm(hi) < target:
        hi *= 2.0
        if hi > 1e3:
            raise ValueError("implied volatility above 1000 / sqrt(tau)")
    lo = hi / 2.0
    while otm(lo) > target:
        lo /= 2.0
        if lo < 1e-12:
            raise ValueError("implied volatility too small to resolve")
    s = brentq(lambda x: otm(x) - target, lo, hi, xtol=1e-16, rtol=4.0 * 2.220446049250313e-16,
               maxiter=500)
    return s / math.sqrt(tau)
