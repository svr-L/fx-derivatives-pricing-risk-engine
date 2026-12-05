"""EURUSD smile from delta quotes, then barrier and touch options by Vanna-Volga.

Run from the repository root:  python examples/eurusd_smile_barriers.py

The curves are kept simple (zero-rate shapes on a grid of nodes); examples/eurusd_vanilla.py
shows how to build them from OIS quotes and FX swap points instead.
"""

import math
from datetime import date

from fi_pricing.term_structure import DiscountCurve

import fx_pricing as fx

VALUATION = date(2025, 1, 2)
PAIR = fx.FxPair("EUR", "USD")
NODES = (0, 30, 91, 182, 365, 730, 1095, 1826)


def curve(zero_rate):
    """Discount curve from a zero-rate function of the time in years."""
    return DiscountCurve.from_discount_factors(
        NODES, [math.exp(-zero_rate(d / 365) * d / 365) for d in NODES], VALUATION)


usd = curve(lambda t: 0.043 - 0.006 * (1 - math.exp(-t / 3)))
eur_in_usd = curve(lambda t: 0.0195 + 0.004 * (1 - math.exp(-t / 4)))  # EUR, USD collateral
forwards = fx.FxForwardCurve(PAIR, VALUATION, 1.0850, eur_in_usd, usd)

# ATM, 25-delta and 10-delta risk reversals and (market) butterflies, in decimals.
quotes = [
    fx.DeltaQuotes("1W", 0.0710, -0.0045, 0.0018),
    fx.DeltaQuotes("1M", 0.0735, -0.0060, 0.0021, -0.0110, 0.0068),
    fx.DeltaQuotes("3M", 0.0760, -0.0075, 0.0024, -0.0138, 0.0078),
    fx.DeltaQuotes("6M", 0.0780, -0.0085, 0.0026, -0.0158, 0.0085),
    fx.DeltaQuotes("1Y", 0.0800, -0.0095, 0.0028, -0.0176, 0.0093),
    fx.DeltaQuotes("2Y", 0.0820, -0.0100, 0.0030, -0.0186, 0.0100),
]
surface = fx.FxVolSurface.from_quotes(quotes, forwards)  # EURUSD conventions by default

print("SABR (beta = 1) per tenor; quote errors in basis points of volatility")
print(f"{'tenor':>5} {'expiry':>11} {'delta':>8} {'alpha':>7} {'rho':>7} {'nu':>6} "
      f"{'smile BF25':>10} {'ATM':>6} {'RR25':>6} {'BF25':>6} {'RR10':>6} {'BF10':>6}")
for s in surface.smiles:
    c = s.calibration
    errs = [c.atm_error, c.risk_reversal_errors[0.25], c.butterfly_errors[0.25]]
    errs += [c.risk_reversal_errors.get(0.10, math.nan), c.butterfly_errors.get(0.10, math.nan)]
    print(f"{s.quotes.tenor:>5} {s.expiry.isoformat():>11} {s.delta_type:>8} "
          f"{s.sabr.alpha:7.4f} {s.sabr.rho:+7.3f} {s.sabr.nu:6.3f} "
          f"{c.smile_strangles[0.25] * 100:9.3f}% " + " ".join(f"{e * 1e4:6.2f}" for e in errs))
print("calendar arbitrage at fixed moneyness:", surface.calendar_violations() or "none")

# SABR is exact on the ATM and 25-delta quotes and misses the fatter 10-delta wing.
# Fitting all five quotes in least squares spreads the errors instead.
fitted = fx.FxVolSurface.from_quotes(quotes, forwards, fit_ten_delta=True)
print("\nWith fit_ten_delta=True: largest quote error and RMS, basis points of volatility")
for s in fitted.smiles[1:]:
    c = s.calibration
    errs = [c.atm_error, *c.risk_reversal_errors.values(), *c.butterfly_errors.values()]
    print(f"{s.quotes.tenor:>5}  max {max(abs(e) for e in errs) * 1e4:5.2f}  rms {c.rmse * 1e4:5.2f}")

# A smile between pillars: total variance interpolated at fixed moneyness.
smile = surface.smile(date(2025, 8, 15))
pillars = smile.vanna_volga_pillars()
print(f"\nSmile for an expiry on {smile.expiry} (delivery {smile.delivery}):")
for label, k, v in zip(("25P", "ATM", "25C"), pillars.strikes, pillars.vols, strict=True):
    print(f"  {label}  strike {k:.5f}  vol {v:.3%}")

print("\n6M EUR call / USD put, strike 1.10, notional EUR 10mm (premium in USD)")
print(f"{'barrier':>22} {'BS at ATM vol':>14} {'Vanna-Volga':>12} {'survival':>9}")
for barrier, kind in ((1.16, "up_out"), (1.16, "up_in"), (1.04, "down_out"), (1.04, "down_in")):
    option = fx.FxBarrierOption.from_tenor(PAIR, VALUATION, "6M", 1.10, barrier, kind,
                                           notional=10e6)
    vv = fx.vanna_volga_barrier(option, forwards, surface)
    print(f"{kind + ' ' + format(barrier, '.2f'):>22} {vv.bs_premium:14,.0f} {vv.premium:12,.0f} "
          f"{vv.survival_probability:9.3f}")

print("\n3M touches paying USD 1mm")
print(f"{'option':>26} {'BS at ATM vol':>14} {'Vanna-Volga':>12} {'P(touch)':>9}")
for barrier, direction, kind in ((1.00, "down", "one_touch"), (1.065, "down", "one_touch"),
                                 (1.17, "up", "one_touch"), (1.04, "down", "no_touch")):
    option = fx.FxTouchOption.from_tenor(PAIR, VALUATION, "3M", barrier, direction, kind=kind,
                                         payout=1e6)
    vv = fx.vanna_volga_touch(option, forwards, surface)
    print(f"{kind + ' ' + direction + ' ' + format(barrier, '.3f'):>26} {vv.bs_premium:14,.0f} "
          f"{vv.premium:12,.0f} {1 - vv.survival_probability:9.3f}")
