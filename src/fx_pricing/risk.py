"""Market-quote FX risk and finite-difference P&L explain.

The quote-risk coordinates are the *quoted* ATM, RR and BF (market or smile
strangle as configured) for each surface tenor. Each node bump is followed by a
fresh SABR fit; risk is therefore not a derivative with respect to arbitrary SABR
parameters. The same engine handles vanilla Black-on-smile prices and dated
Vanna-Volga barrier/touch premiums.

Spot conventions:
  sticky_delta: preserve ATM/RR/BF quotes and refit the smile after spot moves.
  sticky_strike: preserve the *absolute-strike* volatility function for each
                expiry as the forward moves; recalculated delta-pillar locations
                still feed the Vanna-Volga hedge.
Both are instantaneous quote/vol assumptions. Barriers are never silently
crossed, and neither rule models the market's actual smile dynamics.

All P&L below is PV **today** in the quote currency, not spot-date premium.
Derivatives are per 1.0 of spot or absolute volatility (e.g. 0.01 = 1 vol point),
whereas rate shifts are input in basis points. Scenario shocks and finite
bump sizes are deliberately separate. The first/second-order explanation omits
cross-gammas unless explicitly requested for spot-versus-quote pairs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from collections.abc import Mapping, Sequence

from .barriers import FxBarrierOption, FxTouchOption
from .market import FxForwardCurve
from .options import FxVanilla, garman_kohlhagen
from .smile import FxSmile, FxVolSurface, Smile
from .vanna_volga import vanna_volga_barrier, vanna_volga_touch

FxTrade = FxVanilla | FxBarrierOption | FxTouchOption


@dataclass(frozen=True)
class FxPosition:
    """An FX trade with a signed number of contracts (negative means short)."""

    instrument: FxTrade
    quantity: float = 1.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.quantity):
            raise ValueError("position quantity must be finite")


_QUOTE_FIELDS = ("atm", "rr25", "bf25", "rr10", "bf10")
_SPOT_RULES = ("sticky_delta", "sticky_strike")


@dataclass(frozen=True, order=True)
class QuoteKey:
    tenor: str
    field: str

    def __post_init__(self) -> None:
        if self.field not in _QUOTE_FIELDS:
            raise ValueError(f"quote field must be one of {_QUOTE_FIELDS}")


@dataclass(frozen=True)
class QuoteSensitivity:
    """Central finite differences in absolute-volatility quote units.

    ``pv01`` is the signed first-order P&L from a +0.0001 quote shift. It is not
    divided by a percentage and is meaningful for RR/BF as well as ATM.
    """

    delta: float
    gamma: float
    pv01: float
    bump: float
    up_pv: float
    down_pv: float


@dataclass(frozen=True)
class RateSensitivity:
    """Price change per +1 bp of continuously-compounded curve zero rates."""

    delta_per_bp: float
    gamma_per_bp2: float


@dataclass(frozen=True)
class FxRiskReport:
    pv: float
    spot_delta: float
    spot_gamma: float
    spot_rule: str
    spot_bump: float
    quote_risk: dict[QuoteKey, QuoteSensitivity]
    rate_risk: dict[str, RateSensitivity]
    cross_spot_quote: dict[QuoteKey, float]


@dataclass(frozen=True)
class PnlExplain:
    base_pv: float
    scenario_pv: float
    realised_pnl: float
    spot_linear: float
    spot_convexity: float
    quote_linear: float
    quote_convexity: float
    rates_linear: float
    rates_convexity: float
    spot_quote_cross: float
    explained_pnl: float
    residual: float


@dataclass(frozen=True, eq=False)
class _FrozenStrikeSmile(Smile):
    """Smile used in a sticky-strike spot/rates shock.

    Preserve the original absolute-strike implied-vol function. The forward,
    base-currency DF and spot/forward delta conventions use the shocked market.
    """

    forward: float
    tau: float
    base_df: float
    delta_type: str
    atm_type: str
    reference: Smile

    def vol(self, strike: float) -> float:
        return self.reference.vol(strike)


@dataclass(frozen=True)
class _FrozenStrikeSurface:
    reference: FxVolSurface
    forward_curve: FxForwardCurve

    def smile(self, expiry, delivery=None) -> Smile:
        pair = self.forward_curve.pair
        delivery = delivery or pair.spot_date(expiry)
        original = self.reference.smile(expiry, delivery)
        fc = self.forward_curve
        return _FrozenStrikeSmile(
            fc.forward(delivery), (expiry - fc.valuation_date).days / 365.0,
            fc.base_discount(fc.spot_date, delivery),
            self.reference.convention.delta_type_for(pair, fc.valuation_date, delivery),
            self.reference.convention.atm_type, original,
        )

    def vol(self, expiry, strike, delivery=None) -> float:
        return self.smile(expiry, delivery).vol(strike)


def _quote_keys(surface: FxVolSurface) -> tuple[QuoteKey, ...]:
    return tuple(
        QuoteKey(smile.quotes.tenor, field)
        for smile in surface.smiles
        for field in _QUOTE_FIELDS
        if getattr(smile.quotes, field) is not None
    )


class FxRiskEngine:
    """Full revaluation of a book under spot, ATM/RR/BF and parallel rates shocks.

    The object holds no valuation cache that would be invalid under a scenario.
    Risk is returned separately in *quote PV* units. Surface construction and
    subsequent SABR calibration follow the same conventions as the input surface.

    Trades may be passed directly (long one unit), or as ``FxPosition`` with
    a signed quantity. ``exotic_model`` chooses Vanna-Volga (default) or
    constant-ATM Black-Scholes;
    the latter is a control model, not a replacement for the Vanna-Volga calibration.
    """

    def __init__(self, trades: Sequence[FxTrade | FxPosition], surface: FxVolSurface, *,
                 spot_rule: str = "sticky_delta", exotic_model: str = "vanna_volga") -> None:
        if spot_rule not in _SPOT_RULES:
            raise ValueError(f"spot_rule must be one of {_SPOT_RULES}")
        if exotic_model not in ("vanna_volga", "black_scholes"):
            raise ValueError("exotic_model must be 'vanna_volga' or 'black_scholes'")
        if not trades:
            raise ValueError("at least one FX trade is required")
        positions = tuple(p if isinstance(p, FxPosition) else FxPosition(p) for p in trades)
        for position in positions:
            trade = position.instrument
            if trade.pair != surface.forward_curve.pair:
                raise ValueError("trade currency pair differs from the FX surface")
            if trade.expiry <= surface.forward_curve.valuation_date:
                raise ValueError("risk requires unexpired options with positive time to expiry")
        fits = {s.calibration.fit_ten_delta for s in surface.smiles}
        if len(fits) != 1:
            raise ValueError("all tenor smiles must use the same 10-delta fit setting")
        self.trades = tuple(trades)
        self.positions = positions
        self.surface = surface
        self.spot_rule = spot_rule
        self.exotic_model = exotic_model
        self.fit_ten_delta = fits.pop()

    @property
    def forward_curve(self) -> FxForwardCurve:
        return self.surface.forward_curve

    @property
    def quote_keys(self) -> tuple[QuoteKey, ...]:
        return _quote_keys(self.surface)

    def _with_quotes(self, shifts: Mapping[QuoteKey, float]) -> FxVolSurface:
        """Recalibrate only quoted tenor slices changed by a market-quote shock."""
        if not shifts:
            return self.surface
        keys = set(self.quote_keys)
        for key, change in shifts.items():
            if key not in keys:
                raise ValueError(f"no quoted surface node {key}")
            if not math.isfinite(change):
                raise ValueError("quote shifts must be finite")
        smiles = []
        for original in self.surface.smiles:
            d = {key.field: change for key, change in shifts.items()
                 if key.tenor == original.quotes.tenor}
            if d:
                values = {field: getattr(original.quotes, field) + change
                          for field, change in d.items()}
                q = replace(original.quotes, **values)
                smiles.append(FxSmile.from_quotes(q, self.forward_curve,
                                                  self.surface.convention,
                                                  fit_ten_delta=self.fit_ten_delta))
            else:
                smiles.append(original)
        return FxVolSurface(self.forward_curve, tuple(smiles), self.surface.convention)

    def _scenario(self, *, spot_change: float = 0.0,
                  quote_shifts: Mapping[QuoteKey, float] | None = None,
                  base_rate_bp: float = 0.0, quote_rate_bp: float = 0.0):
        shifted_surface = self._with_quotes(quote_shifts or {})
        fc = self.forward_curve
        if any(not math.isfinite(x) for x in (spot_change, base_rate_bp, quote_rate_bp)):
            raise ValueError("scenario shocks must be finite")
        new_spot = fc.spot + spot_change
        if new_spot <= 0.0:
            raise ValueError("spot shock implies a non-positive FX spot")
        changed = bool(spot_change or base_rate_bp or quote_rate_bp)
        if not changed:
            return fc, shifted_surface
        bumped = replace(
            fc, spot=new_spot, base_curve=fc.base_curve.bumped(base_rate_bp),
            quote_curve=fc.quote_curve.bumped(quote_rate_bp),
        )
        if self.spot_rule == "sticky_strike":
            return bumped, _FrozenStrikeSurface(shifted_surface, bumped)
        # Preserve the market quote coordinates, not the old SABR parameters.
        new_smiles = tuple(FxSmile.from_quotes(s.quotes, bumped, shifted_surface.convention,
                            fit_ten_delta=self.fit_ten_delta) for s in shifted_surface.smiles)
        return bumped, FxVolSurface(bumped, new_smiles, shifted_surface.convention)

    def price(self, *, spot_change: float = 0.0,
              quote_shifts: Mapping[QuoteKey, float] | None = None,
              base_rate_bp: float = 0.0, quote_rate_bp: float = 0.0) -> float:
        """Reprice the complete book for concurrent finite market shocks."""
        from .barriers import black_scholes_barrier, black_scholes_touch

        fc, surface = self._scenario(spot_change=spot_change, quote_shifts=quote_shifts,
                                     base_rate_bp=base_rate_bp, quote_rate_bp=quote_rate_bp)
        total = 0.0
        for position in self.positions:
            trade = position.instrument
            if isinstance(trade, FxVanilla):
                vol = surface.vol(trade.expiry, trade.strike, trade.delivery)
                total += position.quantity * garman_kohlhagen(trade, fc, vol).pv
            elif isinstance(trade, FxBarrierOption):
                if self.exotic_model == "vanna_volga":
                    total += position.quantity * vanna_volga_barrier(trade, fc, surface).pv
                else:
                    vol = surface.smile(trade.expiry, trade.delivery).vol(
                        surface.smile(trade.expiry, trade.delivery).atm_strike())
                    total += position.quantity * black_scholes_barrier(trade, fc, vol).pv
            elif isinstance(trade, FxTouchOption):
                if self.exotic_model == "vanna_volga":
                    total += position.quantity * vanna_volga_touch(trade, fc, surface).pv
                else:
                    s = surface.smile(trade.expiry, trade.delivery)
                    total += position.quantity * black_scholes_touch(trade, fc, s.vol(s.atm_strike())).pv
            else:
                raise TypeError(f"unsupported instrument: {type(trade).__name__}")
        return total

    def risk(self, *, spot_relative_bump: float = 1e-4, quote_bump: float = 1e-4,
             rate_bump_bp: float = 1.0, include_rates: bool = True,
             include_cross_spot_quote: bool = False) -> FxRiskReport:
        """Central gradients/gammas; optional spot×quote cross derivatives.

        If the payoff has a barrier at (or extremely close to) an endpoint of the
        spot bump, this routine raises instead of returning a misleading greek.
        """
        if min(spot_relative_bump, quote_bump, rate_bump_bp) <= 0.0 or not all(
            math.isfinite(x) for x in (spot_relative_bump, quote_bump, rate_bump_bp)
        ):
            raise ValueError("finite-difference bumps must be positive and finite")
        h = self.forward_curve.spot * spot_relative_bump
        for position in self.positions:
            trade = position.instrument
            if isinstance(trade, (FxBarrierOption, FxTouchOption)):
                if trade.barrier >= self.forward_curve.spot - h and trade.barrier <= (
                    self.forward_curve.spot + h
                ):
                    raise ValueError("spot finite-difference grid touches a barrier")
        p0 = self.price()
        pu, pd = self.price(spot_change=h), self.price(spot_change=-h)
        spot_delta = (pu - pd) / (2.0 * h)
        spot_gamma = (pu - 2.0 * p0 + pd) / (h * h)
        q_risk: dict[QuoteKey, QuoteSensitivity] = {}
        cross: dict[QuoteKey, float] = {}
        for key in self.quote_keys:
            up, down = {key: quote_bump}, {key: -quote_bump}
            vp, vm = self.price(quote_shifts=up), self.price(quote_shifts=down)
            q_risk[key] = QuoteSensitivity(
                (vp - vm) / (2.0 * quote_bump),
                (vp - 2.0 * p0 + vm) / (quote_bump * quote_bump),
                (vp - vm) * 1e-4 / (2.0 * quote_bump),
                quote_bump, vp, vm,
            )
            if include_cross_spot_quote:
                pp = self.price(spot_change=h, quote_shifts=up)
                pm = self.price(spot_change=h, quote_shifts=down)
                mp = self.price(spot_change=-h, quote_shifts=up)
                mm = self.price(spot_change=-h, quote_shifts=down)
                cross[key] = (pp - pm - mp + mm) / (4.0 * h * quote_bump)
        rates: dict[str, RateSensitivity] = {}
        if include_rates:
            for label, arg in (("base", "base_rate_bp"), ("quote", "quote_rate_bp")):
                vp = self.price(**{arg: rate_bump_bp})
                vm = self.price(**{arg: -rate_bump_bp})
                rates[label] = RateSensitivity(
                    (vp - vm) / (2.0 * rate_bump_bp),
                    (vp - 2 * p0 + vm) / (rate_bump_bp ** 2),
                )
        return FxRiskReport(p0, spot_delta, spot_gamma, self.spot_rule, h, q_risk, rates,
                            cross)

    def pnl_explain(self, report: FxRiskReport, *, spot_change: float = 0.0,
                    quote_shifts: Mapping[QuoteKey, float] | None = None,
                    base_rate_bp: float = 0.0, quote_rate_bp: float = 0.0) -> PnlExplain:
        """Compare Taylor attribution with actual full scenario revaluation.

        The residual includes cross-quote and rate cross-gammas, any excluded
        spot×quote cross terms and third/higher-order contributions, plus the
        finite-difference truncation error. No causality claim is made.
        """
        if report.spot_rule != self.spot_rule:
            raise ValueError("the report uses a different spot-risk convention")
        shocks = quote_shifts or {}
        for key in shocks:
            if key not in report.quote_risk:
                raise ValueError(f"missing quote risk coordinate {key}")
        if (base_rate_bp or quote_rate_bp) and not report.rate_risk:
            raise ValueError("report excludes rate risk but scenario shocks rate curves")
        full = self.price(spot_change=spot_change, quote_shifts=shocks,
                          base_rate_bp=base_rate_bp, quote_rate_bp=quote_rate_bp)
        sl = report.spot_delta * spot_change
        sg = 0.5 * report.spot_gamma * spot_change ** 2
        ql = sum(report.quote_risk[k].delta * x for k, x in shocks.items())
        qg = 0.5 * sum(report.quote_risk[k].gamma * x * x for k, x in shocks.items())
        rl = sum(report.rate_risk[k].delta_per_bp * x for k, x in
                 (("base", base_rate_bp), ("quote", quote_rate_bp)) if x)
        rg = 0.5 * sum(report.rate_risk[k].gamma_per_bp2 * x * x for k, x in
                      (("base", base_rate_bp), ("quote", quote_rate_bp)) if x)
        cross = spot_change * sum(report.cross_spot_quote.get(k, 0.0) * x
                                  for k, x in shocks.items())
        explained = sl + sg + ql + qg + rl + rg + cross
        realised = full - report.pv
        return PnlExplain(report.pv, full, realised, sl, sg, ql, qg, rl, rg, cross,
                          explained, realised - explained)
