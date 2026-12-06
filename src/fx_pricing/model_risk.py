"""Model-quality reports: calibration, slice checks and VV hedge stability.

These are *diagnostics*, not a certificate of static/dynamic arbitrage freedom.
For SABR the butterfly check covers the implementation's bounded strike grid;
total-variance term structure monotonicity at fixed forward moneyness is only a
heuristic indicator, not an exhaustive calendar-spread arbitrage test.
"""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Sequence

from .barriers import (
    FxBarrierOption,
    FxTouchOption,
    barrier_greeks,
    model_inputs,
    touch_greeks,
)
from .smile import FxVolSurface
from .vanna_volga import (
    HedgeDiagnostics,
    hedge_diagnostics,
    vanna_volga_barrier,
    vanna_volga_touch,
)


@dataclass(frozen=True)
class SliceQuality:
    tenor: str
    fit_rmse_bp_vol: float
    largest_quote_error_bp_vol: float
    has_ten_delta: bool
    fit_within_tolerance: bool
    checked_butterfly_passed: bool | None


@dataclass(frozen=True)
class ExoticQuality:
    instrument: str
    expiry: str
    premium: float
    clipped: bool
    clipping_adjustment: float
    hedge: HedgeDiagnostics

    @property
    def warning(self) -> bool:
        return self.clipped or not self.hedge.passed


@dataclass(frozen=True)
class FxModelQuality:
    slices: tuple[SliceQuality, ...]
    term_structure_warning_count: int
    exotics: tuple[ExoticQuality, ...]

    @property
    def warnings(self) -> int:
        return (sum(not q.fit_within_tolerance or q.checked_butterfly_passed is False
                    for q in self.slices) + self.term_structure_warning_count
                + sum(q.warning for q in self.exotics))


def inspect_model_quality(
    surface: FxVolSurface,
    trades: Sequence[FxBarrierOption | FxTouchOption] = (),
    *,
    quote_fit_tolerance_bp_vol: float = 2.0,
    hedge_condition_limit: float = 1e4,
    hedge_weight_limit: float = 1e3,
) -> FxModelQuality:
    """Report quote fit, SABR slice checks, term structure and exotic hedge risks.

    Quote-fit tolerance is in *basis points of volatility*, e.g. 2 means
    0.0002 absolute volatility. No pricing is modified by this diagnostic.
    The hedge matrix replicates the actual Greeks used in the VV adjustment;
    for a knock-in this is the associated knock-out, for a touch paid at
    delivery the no-touch, and for a hit-paid touch the one-touch.
    """
    if quote_fit_tolerance_bp_vol < 0:
        raise ValueError("fit tolerance must be non-negative")
    slices = []
    for smile in surface.smiles:
        cal = smile.calibration
        errs = [cal.atm_error, *cal.risk_reversal_errors.values(),
                *cal.butterfly_errors.values()]
        max_err = max(abs(e) for e in errs) * 1e4
        arb = cal.arbitrage
        slices.append(SliceQuality(smile.quotes.tenor, cal.rmse * 1e4, max_err,
                                   smile.quotes.rr10 is not None,
                                   max_err <= quote_fit_tolerance_bp_vol,
                                   arb.passed if arb is not None else None))
    fc = surface.forward_curve
    exotics = []
    for trade in trades:
        if trade.pair != fc.pair:
            raise ValueError("trade and surface use different currency pairs")
        x = model_inputs(trade.expiry, trade.delivery, fc)
        smile = surface.smile(trade.expiry, trade.delivery)
        pillars = smile.vanna_volga_pillars()
        if isinstance(trade, FxBarrierOption):
            result = vanna_volga_barrier(trade, fc, surface)
            greeks = barrier_greeks(x.spot, trade.strike, trade.barrier, x.tau,
                                    x.domestic_df, x.foreign_df, pillars.atm_vol,
                                    is_call=trade.is_call,
                                    barrier_type=trade.direction + "_out",
                                    rebate=0.0 if trade.knock_in else trade.rebate)
            label = f"{trade.barrier_type} barrier"
        elif isinstance(trade, FxTouchOption):
            result = vanna_volga_touch(trade, fc, surface)
            greeks = touch_greeks(x.spot, trade.barrier, x.tau, x.domestic_df,
                                  x.foreign_df, pillars.atm_vol,
                                  direction=trade.direction,
                                  kind="one_touch" if trade.pay_at_hit else "no_touch",
                                  pay_at_hit=trade.pay_at_hit)
            label = f"{trade.direction} {trade.kind}"
        else:
            raise TypeError("only barrier/touch trades have Vanna-Volga hedge diagnostics")
        diag = hedge_diagnostics(x.spot, x.tau, x.domestic_df, x.foreign_df,
                                 pillars, greeks,
                                 condition_limit=hedge_condition_limit,
                                 weight_limit=hedge_weight_limit)
        exotics.append(ExoticQuality(label, trade.expiry.isoformat(), result.premium,
                                     result.clipped, result.clipping_adjustment, diag))
    return FxModelQuality(tuple(slices), len(surface.total_variance_term_structure_violations()), tuple(exotics))
