"""EURUSD: two OIS curves, the EUR curve implied by FX swap points, and a vanilla.

Everything on the rates side comes from fi_pricing: each currency's OIS curve is
bootstrapped by the rates package on that currency's calendar. All quotes are synthetic.
"""

from datetime import date

from fi_pricing.bootstrap import OISSwapQuote, bootstrap_single_curve
from fi_pricing.conventions import ScheduleSpec, add_months
from fi_pricing.rfr import RfrConvention
from fi_pricing.risk import parallel_curve_risk

from fx_pricing import (
    CurrencyCurves,
    FxForwardCurve,
    FxMarket,
    FxPair,
    FxSwapQuote,
    FxVanilla,
    Target,
    UnitedStatesSettlement,
    garman_kohlhagen,
    implied_curve_from_swap_points,
)

VD = date(2025, 1, 2)
EURUSD = FxPair("EUR", "USD")
SPOT, VOL = 1.0850, 0.085
TENORS = ["SN", "1W", "1M", "3M", "6M", "1Y", "2Y", "5Y"]

# ---------------------------------------------------------------------------
# 1. Spot dates: a US holiday on T+1 counts, one on T+2 does not.
# ---------------------------------------------------------------------------
print("EURUSD spot dates")
for trade in (date(2025, 7, 2), date(2025, 7, 3), date(2025, 12, 23)):
    print(f"  traded {trade}  ->  spot {EURUSD.spot_date(trade)}")


# ---------------------------------------------------------------------------
# 2. One OIS curve per currency, bootstrapped by fi_pricing on its own calendar.
#    (SOFR fixings follow the SIFMA calendar, which also closes on Good Friday;
#    the US settlement calendar is a close stand-in for this illustration.)
# ---------------------------------------------------------------------------
def ois_curve(par_rates, calendar, index):
    spot = calendar.workday(VD, 2)
    quotes = [
        OISSwapQuote(
            add_months(spot, 12 * years), rate, rfr=RfrConvention(index=index),
            schedule_spec=ScheduleSpec(1, payment_lag_days=2),
        )
        for years, rate in par_rates
    ]
    return bootstrap_single_curve(VD, ois_swaps=quotes, cal=calendar, spot_lag_days=2).curve


usd = ois_curve([(1, 0.0410), (2, 0.0385), (3, 0.0375), (5, 0.0370), (10, 0.0385)],
                UnitedStatesSettlement(), "SOFR")
eur = ois_curve([(1, 0.0215), (2, 0.0212), (3, 0.0218), (5, 0.0230), (10, 0.0255)],
                Target(), "ESTR")

# ---------------------------------------------------------------------------
# 3. FX swap points. Here they are generated from the EUR OIS curve shifted by
#    -15bp, a stand-in for the cross-currency basis, and rounded to 0.01 pip.
# ---------------------------------------------------------------------------
generator = FxForwardCurve(EURUSD, VD, SPOT, eur.bumped(-15.0), usd)
quotes = [FxSwapQuote(t, round(generator.points(EURUSD.value_date(VD, t)), 2)) for t in TENORS]

# ---------------------------------------------------------------------------
# 4. The EUR curve under USD collateral, implied by the points, and the market.
#    The shortest tenors show less than -15bp: parity pins the curve only from the
#    spot date on, and without ON and TN quotes the stretch before spot is
#    interpolated.
# ---------------------------------------------------------------------------
implied = implied_curve_from_swap_points(EURUSD, VD, SPOT, quotes, usd)
curves = CurrencyCurves(
    VD, {("USD", "USD"): usd, ("EUR", "EUR"): eur, ("EUR", "USD"): implied.curve}
)
market = FxMarket(curves, {"EURUSD": SPOT})
forwards = market.forward_curve(EURUSD, collateral="USD")

print("\nEURUSD forwards under USD collateral")
print("  tenor  value date    points   outright   EUR basis vs ESTR")
for quote in quotes:
    value_date = EURUSD.value_date(VD, quote.tenor)
    days = (value_date - VD).days
    print(f"  {quote.tenor:>5s}  {value_date}  {quote.points:8.2f}   {forwards.forward(value_date):.5f}"
          f"   {curves.basis_bp('EUR', 'USD', days):+6.2f} bp")

# ---------------------------------------------------------------------------
# 5. A 6M EUR call / USD put on 10 million EUR.
# ---------------------------------------------------------------------------
option = FxVanilla.from_tenor(EURUSD, VD, "6M", 1.10, notional=10_000_000)
result = garman_kohlhagen(option, forwards, VOL)
print(f"\n6M EUR call, strike 1.1000, vol {VOL:.1%}")
print(f"  spot {forwards.spot_date}  expiry {option.expiry}  delivery {option.delivery}")
print(f"  forward to delivery        : {result.forward:.5f}")
print(f"  premium at spot            : USD {result.premium:,.2f}"
      f"  ({result.premium / option.notional / EURUSD.pip:.1f} USD pips,"
      f" {result.premium_base_fraction:.3%} EUR)")
print(f"  delta spot / forward       : {result.delta_spot:.4f} / {result.delta_forward:.4f}")
print(f"  premium-adjusted           : {result.delta_spot_premium_adjusted:.4f}"
      f" / {result.delta_forward_premium_adjusted:.4f}")
print(f"  vega per vol point         : USD {result.vega * 0.01:,.2f}")


def pv(eur_curve, usd_curve):
    curve = FxForwardCurve(EURUSD, VD, SPOT, eur_curve, usd_curve)
    return garman_kohlhagen(option, curve, VOL).pv


rho_usd = parallel_curve_risk(lambda c: pv(implied.curve, c), usd).dv01
rho_eur = parallel_curve_risk(lambda c: pv(c, usd), implied.curve).dv01
print(f"  rho per bp, USD / EUR      : USD {rho_usd:,.2f} / {rho_eur:,.2f}"
      "  (other curve held, via fi_pricing.risk)")

# ---------------------------------------------------------------------------
# 6. What ignoring the basis would do: the forward from the two OIS curves.
# ---------------------------------------------------------------------------
naive = garman_kohlhagen(option, FxForwardCurve(EURUSD, VD, SPOT, eur, usd), VOL)
print("\nWith the two OIS curves instead of the implied EUR curve")
print(f"  forward {naive.forward:.5f} ({(naive.forward - result.forward) / EURUSD.pip:+.1f} pips),"
      f" premium {naive.premium / result.premium - 1:+.2%}")
