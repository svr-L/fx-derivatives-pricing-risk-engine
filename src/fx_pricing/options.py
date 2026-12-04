"""Garman-Kohlhagen pricing of FX vanilla options, with explicit dates.

An FX vanilla is Black-76 on the forward to the *delivery* date, with the variance
accumulated to the *expiry* date and the premium discounted in the quote currency:

    PV      = N * P_quote(t, T_del) * Black(F(T_del), K, sigma^2 * tau_exp)
    premium = PV / P_quote(t, s)            (paid on the spot date s)

``tau_exp`` is ACT/365F from the valuation date to the expiry. The four delta
conventions quoted in the FX market are reported, with the discount factors taken
from the spot date to the delivery date:

    forward delta                    phi N(phi d1)
    spot delta                       P_base(s, T_del) phi N(phi d1)
    premium-adjusted forward delta   phi (K / F) N(phi d2)
    premium-adjusted spot delta      P_base(s, T_del) phi (K / F) N(phi d2)

Deltas and gamma are per unit of base-currency notional; PV, premium and vega scale
with the notional. The Black building blocks come from ``fi_pricing.options``.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from fi_pricing.options import black76_forward_premium, black76_greeks, norm_cdf

from .conventions import FxPair, Tenor
from .market import FxForwardCurve


@dataclass(frozen=True)
class FxVanilla:
    """European call or put on the base currency, struck in quote per base."""

    pair: FxPair
    strike: float
    expiry: date
    delivery: date
    is_call: bool = True
    notional: float = 1.0

    def __post_init__(self) -> None:
        if self.strike <= 0.0:
            raise ValueError("strike must be positive")
        if self.notional <= 0.0:
            raise ValueError("notional must be positive")
        if self.delivery < self.expiry:
            raise ValueError("delivery must be on or after the expiry")

    @classmethod
    def from_tenor(
        cls,
        pair: FxPair,
        trade_date: date,
        tenor: str | Tenor,
        strike: float,
        *,
        is_call: bool = True,
        notional: float = 1.0,
    ) -> FxVanilla:
        expiry, delivery = pair.option_dates(trade_date, tenor)
        return cls(pair, strike, expiry, delivery, is_call, notional)


@dataclass(frozen=True)
class GarmanKohlhagenResult:
    forward: float
    vol_time: float
    pv: float
    premium: float
    premium_base_fraction: float
    delta_forward: float
    delta_spot: float
    delta_forward_premium_adjusted: float
    delta_spot_premium_adjusted: float
    gamma_spot: float
    vega: float


def garman_kohlhagen(
    option: FxVanilla, forward_curve: FxForwardCurve, vol: float
) -> GarmanKohlhagenResult:
    """Price ``option`` off ``forward_curve`` at a single Black volatility ``vol``."""
    if option.pair != forward_curve.pair:
        raise ValueError("the option and the forward curve are on different pairs")
    t = forward_curve.valuation_date
    if option.expiry < t:
        raise ValueError("the option has already expired")
    s = forward_curve.spot_date
    forward = forward_curve.forward(option.delivery)
    tau = (option.expiry - t).days / 365.0
    phi = 1 if option.is_call else -1
    k = option.strike

    undiscounted = black76_forward_premium(forward, k, tau, vol, phi)
    pv = option.notional * forward_curve.quote_curve.df(option.delivery, t) * undiscounted
    premium = pv / forward_curve.quote_curve.df(s, t)
    base_df = forward_curve.base_discount(s, option.delivery)

    g = black76_greeks(forward, k, tau, vol, phi)
    if tau > 0.0 and vol > 0.0:
        pa_forward = phi * (k / forward) * norm_cdf(phi * g["d2"])
    else:
        pa_forward = phi * (k / forward) * (1.0 if phi * (forward - k) > 0.0 else 0.0)

    return GarmanKohlhagenResult(
        forward=forward,
        vol_time=tau,
        pv=pv,
        premium=premium,
        premium_base_fraction=premium / (forward_curve.spot * option.notional),
        delta_forward=g["delta"],
        delta_spot=base_df * g["delta"],
        delta_forward_premium_adjusted=pa_forward,
        delta_spot_premium_adjusted=base_df * pa_forward,
        gamma_spot=base_df * g["gamma"] * forward / forward_curve.spot,
        vega=option.notional * forward_curve.quote_curve.df(option.delivery, t) * g["vega"],
    )
