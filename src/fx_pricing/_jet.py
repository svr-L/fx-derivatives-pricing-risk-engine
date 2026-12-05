"""Second-order forward-mode differentiation in two variables.

A ``Jet`` carries a value with its first and second derivatives with respect to two
inputs, here the spot (``x``) and the volatility (``y``). Arithmetic and the functions
below propagate them by the chain rule, so a closed form written with them returns
its delta, gamma, vega, vanna and volga exactly, without bumping. The functions accept
plain floats too and then behave as their ``math`` counterparts.
"""

from __future__ import annotations

import math

from scipy.special import log_ndtr, ndtr

_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)


class Jet:
    __slots__ = ("v", "x", "y", "xx", "xy", "yy")

    def __init__(self, v: float, x: float = 0.0, y: float = 0.0, xx: float = 0.0,
                 xy: float = 0.0, yy: float = 0.0) -> None:
        self.v, self.x, self.y, self.xx, self.xy, self.yy = v, x, y, xx, xy, yy

    @classmethod
    def first(cls, value: float) -> Jet:
        """The first variable (spot) at ``value``."""
        return cls(value, 1.0)

    @classmethod
    def second(cls, value: float) -> Jet:
        """The second variable (volatility) at ``value``."""
        return cls(value, 0.0, 1.0)

    def chain(self, g0: float, g1: float, g2: float) -> Jet:
        """Apply a function with value ``g0``, slope ``g1`` and curvature ``g2`` at ``self.v``."""
        return Jet(g0, g1 * self.x, g1 * self.y,
                   g2 * self.x * self.x + g1 * self.xx,
                   g2 * self.x * self.y + g1 * self.xy,
                   g2 * self.y * self.y + g1 * self.yy)

    def __add__(self, other: Jet | float) -> Jet:
        if isinstance(other, Jet):
            return Jet(self.v + other.v, self.x + other.x, self.y + other.y,
                       self.xx + other.xx, self.xy + other.xy, self.yy + other.yy)
        return Jet(self.v + other, self.x, self.y, self.xx, self.xy, self.yy)

    __radd__ = __add__

    def __neg__(self) -> Jet:
        return Jet(-self.v, -self.x, -self.y, -self.xx, -self.xy, -self.yy)

    def __sub__(self, other: Jet | float) -> Jet:
        return self + (-other)

    def __rsub__(self, other: float) -> Jet:
        return (-self) + other

    def __mul__(self, other: Jet | float) -> Jet:
        if isinstance(other, Jet):
            a, b = self, other
            return Jet(a.v * b.v,
                       a.x * b.v + a.v * b.x,
                       a.y * b.v + a.v * b.y,
                       a.xx * b.v + 2.0 * a.x * b.x + a.v * b.xx,
                       a.xy * b.v + a.x * b.y + a.y * b.x + a.v * b.xy,
                       a.yy * b.v + 2.0 * a.y * b.y + a.v * b.yy)
        return Jet(self.v * other, self.x * other, self.y * other, self.xx * other,
                   self.xy * other, self.yy * other)

    __rmul__ = __mul__

    def reciprocal(self) -> Jet:
        r = 1.0 / self.v
        return self.chain(r, -r * r, 2.0 * r * r * r)

    def __truediv__(self, other: Jet | float) -> Jet:
        if isinstance(other, Jet):
            return self * other.reciprocal()
        return self * (1.0 / other)

    def __rtruediv__(self, other: float) -> Jet:
        return self.reciprocal() * other


def value(a: Jet | float) -> float:
    return a.v if isinstance(a, Jet) else float(a)


def exp(a: Jet | float) -> Jet | float:
    if isinstance(a, Jet):
        e = math.exp(a.v)
        return a.chain(e, e, e)
    return math.exp(a)


def log(a: Jet | float) -> Jet | float:
    if isinstance(a, Jet):
        return a.chain(math.log(a.v), 1.0 / a.v, -1.0 / (a.v * a.v))
    return math.log(a)


def sqrt(a: Jet | float) -> Jet | float:
    if isinstance(a, Jet):
        s = math.sqrt(a.v)
        return a.chain(s, 0.5 / s, -0.25 / (s * a.v))
    return math.sqrt(a)


def ncdf(a: Jet | float) -> Jet | float:
    """Standard normal distribution function."""
    if isinstance(a, Jet):
        pdf = math.exp(-0.5 * a.v * a.v - _LOG_SQRT_2PI)
        return a.chain(float(ndtr(a.v)), pdf, -a.v * pdf)
    return float(ndtr(a))


def log_ncdf(a: Jet | float) -> Jet | float:
    """Logarithm of the standard normal distribution function, accurate in the tails."""
    if isinstance(a, Jet):
        log_n = float(log_ndtr(a.v))
        mills = math.exp(-0.5 * a.v * a.v - _LOG_SQRT_2PI - log_n)  # n(x) / N(x)
        return a.chain(log_n, mills, -mills * (a.v + mills))
    return float(log_ndtr(a))
