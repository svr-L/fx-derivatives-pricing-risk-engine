"""Market-quote / smile-dynamics risk and P&L explain of a synthetic EURUSD book.

Run from the repository root: python examples/eurusd_smile_risk.py
All vols, trades and curves are synthetic; outputs are in USD PV.
"""

import math
from datetime import date

from fi_pricing.term_structure import DiscountCurve

import fx_pricing as fx

valuation = date(2025, 1, 2)
pair = fx.FxPair("EUR", "USD")
nodes = (0, 30, 91, 182, 365, 730, 1095)


def flat_curve(rate):
    return DiscountCurve.from_discount_factors(
        nodes, [math.exp(-rate * d / 365) for d in nodes], valuation)


fc = fx.FxForwardCurve(pair, valuation, 1.085, flat_curve(.021), flat_curve(.043))
quotes = [
    fx.DeltaQuotes("3M", .076, -.0075, .0024, -.0138, .0078),
    fx.DeltaQuotes("6M", .078, -.0085, .0026),
]
surface = fx.FxVolSurface.from_quotes(quotes, fc)
trades = [
    fx.FxVanilla.from_tenor(pair, valuation, "3M", 1.10, notional=3e6),
    fx.FxBarrierOption.from_tenor(pair, valuation, "6M", 1.10, 1.16,
                                  "up_out", notional=2e6),
    fx.FxTouchOption.from_tenor(pair, valuation, "3M", 1.17, "up", payout=250_000),
]

for rule in ("sticky_delta", "sticky_strike"):
    engine = fx.FxRiskEngine(trades, surface, spot_rule=rule)
    risk = engine.risk(include_cross_spot_quote=False)
    changes = {fx.QuoteKey("3M", "atm"): .0002,
               fx.QuoteKey("3M", "rr25"): -.0001,
               fx.QuoteKey("6M", "bf25"): .0001}
    explain = engine.pnl_explain(risk, spot_change=.00025, quote_shifts=changes,
                                 base_rate_bp=0.3, quote_rate_bp=-0.2)
    print(f"\n{rule}: PV ${risk.pv:,.2f}; spot delta ${risk.spot_delta:,.2f} / 1 FX unit")
    print("quote PV01 by tenor / quote field (USD per +1 bp vol):")
    for k, q in risk.quote_risk.items():
        print(f"  {k.tenor:>3} {k.field:>4}: {q.pv01:+10.2f}")
    print(f"rate rho USD per +1 bp base {risk.rate_risk['base'].delta_per_bp:+.2f} / "
          f"quote {risk.rate_risk['quote'].delta_per_bp:+.2f}")
    print(f"full scenario P&L ${explain.realised_pnl:+,.2f}; "
          f"Taylor ${explain.explained_pnl:+,.2f}; "
          f"residual ${explain.residual:+,.2f}")

quality = fx.inspect_model_quality(surface, trades[1:], quote_fit_tolerance_bp_vol=2.0)
print("\nModel quality: warning count", quality.warnings)
for s in quality.slices:
    print(f"  {s.tenor} SABR fit max {s.largest_quote_error_bp_vol:.2f} bp vol; "
          f"butterfly check {s.checked_butterfly_passed}")
for item in quality.exotics:
    print(f"  {item.instrument}: normalized hedge cond "
          f"{item.hedge.scaled_condition_number:.2g}; "
          f"max abs weight {item.hedge.max_abs_weight:.3g}; "
          f"clipped {item.clipped}")
