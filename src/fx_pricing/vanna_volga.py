"""Vanna-Volga pricing of FX barrier and touch options.

The Vanna-Volga method prices an option as its Black-Scholes value at the ATM
volatility plus the cost, at market prices, of the three vanillas that hedge its
vega, vanna and volga: the 25-delta put, the ATM option and the 25-delta call (the
*pillars*, ``VannaVolgaPillars``). With ``A`` the matrix of the pillars' vega, vanna
and volga at the ATM volatility, one column per pillar,

    A q = (vega, vanna, volga) of the option
    adjustment = sum_i q_i [C_market(K_i) - C_BS(K_i)]

The ATM pillar costs nothing, its market and model volatilities being the same.

Vanillas (``vanna_volga_vol``)
    For a vanilla the weights have the closed form of Castagna and Mercurio (2007),
    and the Vanna-Volga price is turned into an implied volatility. This is the smile
    of QuantLib's ``VannaVolgaInterpolation``; it passes through the three pillars.

Barrier options (``vanna_volga_barrier_price``)
    The variant of QuantLib's ``VannaVolgaBarrierEngine``. The adjustment of a
    knock-out option is weighted by the risk-neutral probability of *not* touching the
    barrier before the expiry, at the ATM volatility: a knocked-out option has no smile
    risk left to pay for. The result is floored at zero and capped at the vanilla
    price, and a knock-in option is the vanilla minus the knock-out. The vanilla of the
    in-out relation is priced at ``vanilla_vol``, by default the Vanna-Volga
    volatility of its strike as in QuantLib; the dated functions use the smile.

    Two differences from QuantLib, both deliberate. The option's vega, vanna and volga
    are exact derivatives of the closed form (forward-mode differentiation) where
    QuantLib bumps the volatility by one basis point with one-sided differences: its
    volga then carries a rounding noise of order 1e-8 and a truncation error of order
    1e-4 relative, which moves prices by up to about 1e-6 per unit of notional. And
    rebates: a knock-out rebate (paid at the hit) is part of the knock-out option, as
    in QuantLib, but the cap is the vanilla plus the rebate, where QuantLib caps at the
    vanilla alone; a knock-in rebate (paid at the delivery if the option never knocks
    in) is priced as a Vanna-Volga no-touch, where QuantLib subtracts a knock-out that
    pays the rebate at the hit.

Touch options (``vanna_volga_touch_price``)
    The same weighting applied to touch options: a no-touch and a one-touch paid at
    hit are adjusted with their own greeks and the no-touch probability, and a
    one-touch paid at the delivery is the discounted payout minus the no-touch, which
    keeps the parity between the two. Prices are capped at their no-arbitrage bounds.
    QuantLib has no Vanna-Volga engine for touch options; Bossens, Rayee, Skantzos and
    Deelstra (2010) compare this weighting with others used in the market.

All functions take the no-lag inputs of ``fx_pricing.barriers``: spot, time to expiry,
and the quote- and base-currency discount factors from the spot date to the delivery.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .barriers import (
    FxBarrierOption,
    FxTouchOption,
    Greeks,
    _check_barrier_type,
    _check_direction,
    _check_pair,
    barrier_greeks,
    barrier_price,
    is_touched,
    model_inputs,
    touch_greeks,
    touch_probability,
    vanilla_price,
)
from .black import black_implied_vol, black_price
from .market import FxForwardCurve


@dataclass(frozen=True)
class VannaVolgaPillars:
    """Strikes and market volatilities of the 25-delta put, ATM and 25-delta call."""

    put_strike: float
    put_vol: float
    atm_strike: float
    atm_vol: float
    call_strike: float
    call_vol: float

    def __post_init__(self) -> None:
        if not 0.0 < self.put_strike < self.atm_strike < self.call_strike:
            raise ValueError("pillar strikes must be positive and increasing: put < ATM < call")
        if min(self.put_vol, self.atm_vol, self.call_vol) <= 0.0:
            raise ValueError("pillar volatilities must be positive")

    @property
    def strikes(self) -> tuple[float, float, float]:
        return self.put_strike, self.atm_strike, self.call_strike

    @property
    def vols(self) -> tuple[float, float, float]:
        return self.put_vol, self.atm_vol, self.call_vol


def _vega_unit(forward: float, strike: float, tau: float, vol: float) -> float:
    """Black vega up to a factor common to all strikes (it cancels in the weights)."""
    s = vol * math.sqrt(tau)
    d1 = math.log(forward / strike) / s + 0.5 * s
    return math.exp(-0.5 * d1 * d1)


def vanna_volga_vol(strike: float, forward: float, tau: float, pillars: VannaVolgaPillars) -> float:
    """Vanna-Volga implied volatility at ``strike`` (Castagna-Mercurio weights).

    Discount factors cancel: only the forward to the delivery and the time to expiry
    matter. In the far wings the Vanna-Volga price can leave the no-arbitrage bounds,
    and the function then raises ``ValueError``.
    """
    if strike <= 0.0:
        raise ValueError("strike must be positive")
    k1, k2, k3 = pillars.strikes
    sigma = pillars.atm_vol
    l21, l31, l32 = math.log(k2 / k1), math.log(k3 / k1), math.log(k3 / k2)
    v = _vega_unit(forward, strike, tau, sigma)
    x1 = v / _vega_unit(forward, k1, tau, sigma) * (
        math.log(k2 / strike) * math.log(k3 / strike) / (l21 * l31))
    x2 = v / _vega_unit(forward, k2, tau, sigma) * (
        math.log(strike / k1) * math.log(k3 / strike) / (l21 * l32))
    x3 = v / _vega_unit(forward, k3, tau, sigma) * (
        math.log(strike / k1) * math.log(strike / k2) / (l31 * l32))
    price = black_price(forward, strike, tau, sigma, is_call=True)
    for x, k, vol in zip((x1, x2, x3), pillars.strikes, pillars.vols, strict=True):
        price += x * (black_price(forward, k, tau, vol, is_call=True)
                      - black_price(forward, k, tau, sigma, is_call=True))
    return black_implied_vol(price, forward, strike, tau, is_call=True)


def pillar_greeks(spot: float, tau: float, domestic_df: float, foreign_df: float,
                  pillars: VannaVolgaPillars) -> np.ndarray:
    """Vega, vanna and volga (rows) of the put, ATM and call pillars (columns).

    Black-Scholes greeks at the ATM volatility, per unit of base notional.
    """
    sigma = pillars.atm_vol
    s = sigma * math.sqrt(tau)
    forward = spot * foreign_df / domestic_df
    out = np.empty((3, 3))
    for col, k in enumerate(pillars.strikes):
        d1 = math.log(forward / k) / s + 0.5 * s
        vega = spot * foreign_df * math.sqrt(tau) * math.exp(-0.5 * d1 * d1) / math.sqrt(
            2.0 * math.pi)
        out[0, col] = vega
        out[1, col] = vega / spot * (1.0 - d1 / s)
        out[2, col] = vega * d1 * (d1 - s) / sigma
    return out


def pillar_costs(spot: float, tau: float, domestic_df: float, foreign_df: float,
                 pillars: VannaVolgaPillars) -> np.ndarray:
    """Market minus Black-Scholes premium (at the ATM vol) of the put, ATM and call."""
    forward = spot * foreign_df / domestic_df
    sigma = pillars.atm_vol
    return np.array([
        domestic_df * (black_price(forward, k, tau, vol, is_call=is_call)
                       - black_price(forward, k, tau, sigma, is_call=is_call))
        for k, vol, is_call in zip(pillars.strikes, pillars.vols, (False, True, True), strict=True)
    ])


@dataclass(frozen=True)
class HedgeDiagnostics:
    """Numerical diagnostics of the 3-pillar VV vega/vanna/volga hedge.

    The condition number is computed on the *row-normalised* Greek matrix to
    separate the hedge geometry from arbitrary units of the three Greek rows.
    This is a stability diagnostic, not a proof of market hedge effectiveness.
    """

    raw_condition_number: float
    scaled_condition_number: float
    scaled_singular_values: tuple[float, float, float]
    weights: tuple[float, float, float] | None
    max_abs_weight: float | None
    relative_replication_error: float | None
    well_conditioned: bool
    weight_limit_passed: bool | None

    @property
    def passed(self) -> bool:
        return self.well_conditioned and self.weight_limit_passed is not False


def hedge_diagnostics(
    spot: float,
    tau: float,
    domestic_df: float,
    foreign_df: float,
    pillars: VannaVolgaPillars,
    greeks: Greeks | None = None,
    *,
    condition_limit: float = 1e4,
    weight_limit: float = 1e3,
) -> HedgeDiagnostics:
    """Inspect singular values, hedge weights and Greek replication error.

    With ``greeks=None`` only the hedge matrix is examined. No regularised
    pseudo-inverse or silent hedge clipping is performed: the actual VV pricing
    weights continue to use the original direct solve.
    """
    if condition_limit <= 1.0 or weight_limit <= 0.0:
        raise ValueError("limits must be positive (condition_limit > 1)")
    a = pillar_greeks(spot, tau, domestic_df, foreign_df, pillars)
    row_norm = np.linalg.norm(a, axis=1)
    if np.any(row_norm == 0.0):
        scaled = np.zeros_like(a)
        cond = math.inf
        singular = (0.0, 0.0, 0.0)
    else:
        scaled = a / row_norm[:, None]
        sv = np.linalg.svd(scaled, compute_uv=False)
        singular = tuple(float(x) for x in sv)
        cond = float(sv[0] / sv[-1]) if sv[-1] else math.inf
    raw_cond = float(np.linalg.cond(a))
    w = None
    max_weight = None
    relative_error = None
    within_limit = None
    if greeks is not None:
        target = np.array([greeks.vega, greeks.vanna, greeks.volga])
        try:
            vec = np.linalg.solve(a, target)
            w = tuple(float(x) for x in vec)
            max_weight = float(np.max(np.abs(vec)))
            within_limit = max_weight <= weight_limit
            residual = (a @ vec - target) / np.where(row_norm > 0.0, row_norm, 1.0)
            target_scaled = target / np.where(row_norm > 0.0, row_norm, 1.0)
            relative_error = float(np.linalg.norm(residual) / max(
                np.linalg.norm(target_scaled), np.finfo(float).eps))
        except np.linalg.LinAlgError:
            w, max_weight, within_limit, relative_error = None, math.inf, False, math.inf
    return HedgeDiagnostics(raw_cond, cond, singular, w, max_weight, relative_error,
                            math.isfinite(cond) and cond <= condition_limit,
                            within_limit)


def hedge_weights(greeks: Greeks, spot: float, tau: float, domestic_df: float,
                  foreign_df: float, pillars: VannaVolgaPillars) -> np.ndarray:
    """Quantities of the put, ATM and call pillars with the option's vega, vanna and volga."""
    a = pillar_greeks(spot, tau, domestic_df, foreign_df, pillars)
    return np.linalg.solve(a, np.array([greeks.vega, greeks.vanna, greeks.volga]))


@dataclass(frozen=True)
class VannaVolgaResult:
    """Vanna-Volga price per unit of notional (or of payout), with its components.

    ``bs_price`` is the Black-Scholes value at the ATM volatility and ``adjustment`` the
    difference between the two. ``weights`` are the hedge quantities of the put, ATM
    and call pillars for the instrument that carries the smile risk: the knock-out
    option (also for a knock-in, which is priced through it), the no-touch (also for a
    one-touch paid at the delivery) or the one-touch paid at hit. For barrier options
    ``vanilla_price`` and ``vanilla_vol`` are those of the vanilla in the in-out
    relation; for touch options they are NaN.
    """

    price: float
    bs_price: float
    survival_probability: float
    weights: tuple[float, float, float]
    vanilla_price: float
    vanilla_vol: float
    clipping_adjustment: float = 0.0

    @property
    def clipped(self) -> bool:
        return self.clipping_adjustment != 0.0

    @property
    def adjustment(self) -> float:
        return self.price - self.bs_price


def _adjusted(greeks: Greeks, survival: float, spot: float, tau: float, domestic_df: float,
              foreign_df: float, pillars: VannaVolgaPillars) -> tuple[float, tuple[float, ...]]:
    """Black-Scholes value plus the survival-weighted hedge cost, and the weights."""
    q = hedge_weights(greeks, spot, tau, domestic_df, foreign_df, pillars)
    cost = float(q @ pillar_costs(spot, tau, domestic_df, foreign_df, pillars))
    return greeks.price + survival * cost, (float(q[0]), float(q[1]), float(q[2]))


def _check_time(tau: float) -> None:
    if tau <= 0.0:
        raise ValueError("Vanna-Volga needs a positive time to expiry")


def vanna_volga_barrier_price(
    spot: float,
    strike: float,
    barrier: float,
    tau: float,
    domestic_df: float,
    foreign_df: float,
    pillars: VannaVolgaPillars,
    *,
    is_call: bool,
    barrier_type: str,
    rebate: float = 0.0,
    vanilla_vol: float | None = None,
) -> VannaVolgaResult:
    """Vanna-Volga premium of a single-barrier option per unit of base notional."""
    _check_barrier_type(barrier_type)
    _check_time(tau)
    direction = "up" if barrier_type.startswith("up") else "down"
    if is_touched(spot, barrier, direction):
        raise ValueError(
            f"the spot {spot} is already beyond the {direction} barrier {barrier}: "
            "the option has knocked in or out"
        )
    forward = spot * foreign_df / domestic_df
    if vanilla_vol is None:
        vanilla_vol = vanna_volga_vol(strike, forward, tau, pillars)
    vanilla = vanilla_price(spot, strike, tau, domestic_df, foreign_df, vanilla_vol,
                            is_call=is_call)
    knock_in = barrier_type.endswith("in")
    out_rebate = 0.0 if knock_in else rebate
    greeks = barrier_greeks(spot, strike, barrier, tau, domestic_df, foreign_df,
                            pillars.atm_vol, is_call=is_call, barrier_type=direction + "_out",
                            rebate=out_rebate)
    survival = 1.0 - touch_probability(spot, barrier, tau, domestic_df, foreign_df,
                                       pillars.atm_vol, direction=direction)
    raw_out, weights = _adjusted(greeks, survival, spot, tau, domestic_df, foreign_df,
                                 pillars)
    out = min(max(raw_out, 0.0), vanilla + out_rebate * max(1.0, domestic_df))
    clipping = out - raw_out
    if not knock_in:
        return VannaVolgaResult(out, greeks.price, survival, weights, vanilla, vanilla_vol,
                                clipping)
    price = vanilla - out
    bs_in = barrier_price(spot, strike, barrier, tau, domestic_df, foreign_df, pillars.atm_vol,
                          is_call=is_call, barrier_type=barrier_type)
    if rebate:
        nt = vanna_volga_touch_price(spot, barrier, tau, domestic_df, foreign_df, pillars,
                                     direction=direction, kind="no_touch")
        price += rebate * nt.price
        bs_in += rebate * nt.bs_price
    return VannaVolgaResult(price, bs_in, survival, weights, vanilla, vanilla_vol,
                            -clipping)


def vanna_volga_touch_price(
    spot: float,
    barrier: float,
    tau: float,
    domestic_df: float,
    foreign_df: float,
    pillars: VannaVolgaPillars,
    *,
    direction: str,
    kind: str = "one_touch",
    pay_at_hit: bool = False,
) -> VannaVolgaResult:
    """Vanna-Volga premium of a one-touch or no-touch per unit of quote-currency payout."""
    _check_direction(direction)
    _check_time(tau)
    if kind not in ("one_touch", "no_touch"):
        raise ValueError(f"unknown touch kind {kind!r}")
    if pay_at_hit and kind == "no_touch":
        raise ValueError("a no-touch can only pay at the delivery")
    if is_touched(spot, barrier, direction):
        raise ValueError(f"the spot {spot} is already beyond the {direction} barrier {barrier}")
    survival = 1.0 - touch_probability(spot, barrier, tau, domestic_df, foreign_df,
                                       pillars.atm_vol, direction=direction)
    nan = float("nan")
    args = (spot, barrier, tau, domestic_df, foreign_df, pillars.atm_vol)
    if kind == "one_touch" and pay_at_hit:
        greeks = touch_greeks(*args, direction=direction, kind="one_touch", pay_at_hit=True)
        raw, weights = _adjusted(greeks, survival, spot, tau, domestic_df, foreign_df,
                                 pillars)
        price = min(max(raw, 0.0), max(1.0, domestic_df))
        return VannaVolgaResult(price, greeks.price, survival, weights, nan, nan,
                                price - raw)
    greeks = touch_greeks(*args, direction=direction, kind="no_touch")
    raw_nt, weights = _adjusted(greeks, survival, spot, tau, domestic_df, foreign_df,
                                 pillars)
    nt = min(max(raw_nt, 0.0), domestic_df)
    clipping = nt - raw_nt
    if kind == "no_touch":
        return VannaVolgaResult(nt, greeks.price, survival, weights, nan, nan, clipping)
    return VannaVolgaResult(domestic_df - nt, domestic_df - greeks.price, survival, weights,
                            nan, nan, -clipping)


# --------------------------------------------------------------------------- dated trades


@dataclass(frozen=True)
class FxVannaVolgaResult:
    """Vanna-Volga price of a dated barrier or touch option.

    ``premium`` (paid on the spot date) and ``pv`` (today) are in quote currency for
    the whole notional or payout, as is ``bs_premium``, the Black-Scholes premium at the
    ATM volatility. ``pillars`` are the vanillas of the hedge, read on the smile of the
    option's expiry. ``vanilla_vol`` is the smile volatility at the strike of a barrier
    option (NaN for touch options).
    """

    premium: float
    pv: float
    bs_premium: float
    survival_probability: float
    weights: tuple[float, float, float]
    pillars: VannaVolgaPillars
    vanilla_vol: float
    forward: float
    vol_time: float
    clipping_adjustment: float = 0.0

    @property
    def clipped(self) -> bool:
        return self.clipping_adjustment != 0.0

    @property
    def adjustment(self) -> float:
        return self.premium - self.bs_premium


def _smile_for(source, expiry, delivery, x) -> object:
    """The smile of ``expiry``: from a surface (anything with ``smile``) or as given."""
    smile = source.smile(expiry, delivery) if hasattr(source, "smile") else source
    if not (math.isclose(smile.forward, x.forward, rel_tol=1e-12)
            and math.isclose(smile.tau, x.tau, rel_tol=1e-12, abs_tol=1e-15)
            and math.isclose(smile.base_df, x.foreign_df, rel_tol=1e-12)):
        raise ValueError("the smile is not the one of this option's expiry and delivery")
    return smile


def vanna_volga_barrier(
    option: FxBarrierOption, forward_curve: FxForwardCurve, smile
) -> FxVannaVolgaResult:
    """Vanna-Volga price of a barrier option off a surface or the smile of its expiry.

    ``smile`` is an ``FxVolSurface`` or a smile object of ``fx_pricing.smile`` built for
    the option's expiry and delivery. The pillars are the smile's 25-delta put, ATM and
    25-delta call; the vanilla of the in-out relation is priced at the smile's
    volatility for the strike.
    """
    _check_pair(option.pair, forward_curve)
    x = model_inputs(option.expiry, option.delivery, forward_curve)
    s = _smile_for(smile, option.expiry, option.delivery, x)
    pillars = s.vanna_volga_pillars()
    vanilla_vol = s.vol(option.strike)
    r = vanna_volga_barrier_price(x.spot, option.strike, option.barrier, x.tau, x.domestic_df,
                                  x.foreign_df, pillars, is_call=option.is_call,
                                  barrier_type=option.barrier_type, rebate=option.rebate,
                                  vanilla_vol=vanilla_vol)
    n = option.notional
    return FxVannaVolgaResult(n * r.price, n * r.price * x.spot_date_df, n * r.bs_price,
                              r.survival_probability, r.weights, pillars, vanilla_vol,
                              x.forward, x.tau, n * r.clipping_adjustment)


def vanna_volga_touch(
    option: FxTouchOption, forward_curve: FxForwardCurve, smile
) -> FxVannaVolgaResult:
    """Vanna-Volga price of a one-touch or no-touch off a surface or its expiry's smile."""
    _check_pair(option.pair, forward_curve)
    x = model_inputs(option.expiry, option.delivery, forward_curve)
    s = _smile_for(smile, option.expiry, option.delivery, x)
    pillars = s.vanna_volga_pillars()
    r = vanna_volga_touch_price(x.spot, option.barrier, x.tau, x.domestic_df, x.foreign_df,
                                pillars, direction=option.direction, kind=option.kind,
                                pay_at_hit=option.pay_at_hit)
    n = option.payout
    return FxVannaVolgaResult(n * r.price, n * r.price * x.spot_date_df, n * r.bs_price,
                              r.survival_probability, r.weights, pillars, float("nan"),
                              x.forward, x.tau, n * r.clipping_adjustment)
