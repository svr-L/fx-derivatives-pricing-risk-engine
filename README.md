# FX derivatives Pricing and Risk Engine

First layer of an FX options library built on the rates package `fi-pricing`: the
multi-currency market, the FX date rules and Garman-Kohlhagen pricing with explicit
dates. Rates infrastructure is reused
rather than rewritten; what is FX-specific lives here.

## Scope (0.1)

- **Calendars:** TARGET (rules from fi-pricing), US settlement and joint calendars,
  with business-day `advance` by days, weeks, months and years and the end-of-month
  rule. Each currency has a registered calendar; `register_currency_calendar` adds one.
- **Date rules:** spot date (T+2 by default; a USD holiday on T+1 counts, the spot date
  itself must be good in USD), forward value dates for spot-starting tenors, and option
  expiry and delivery dates.
- **Multi-currency market:** discount curves keyed by `(currency, collateral currency)`;
  the curve of the non-collateral currency implied by FX swap points; FX forwards by
  covered interest parity counted from the spot date; the implied cross-currency basis
  against a currency's own OIS curve.
- **Garman-Kohlhagen with explicit dates:** variance to the expiry, discounting to the
  delivery, premium paid on the spot date; forward, spot and premium-adjusted deltas,
  spot gamma and vega.

## What comes from fi-pricing

- `DiscountCurve` with log-linear discount factors, the TARGET holiday rules and month
  arithmetic;
- Black-76 and its Greeks;
- OIS bootstrap and compounded overnight rates, to build each currency's curve on its
  own calendar (`examples/eurusd_vanilla.py` builds SOFR and ESTR curves this way);
- bump-and-reprice risk: the rho in each currency is `parallel_curve_risk` on that
  currency's curve.

## Not yet

- ON and TN swap points: the curve between today and the spot date is interpolated;
- calendars other than EUR and USD;
- volatility smiles quoted in delta (ATM, risk reversals, butterflies) and the
  delta-to-strike conversion;
- Vanna-Volga for barriers and touches; local-stochastic volatility and Monte Carlo;
- the three-factor rates-FX hybrid for long-dated FX.

## A date rule to confirm

Month and year option tenors fix the delivery from the spot date and expire on the
latest business day of both currencies whose spot date is the delivery. For EURUSD that
day does not exist for about 3% of trade dates, always because the natural expiry is a
US holiday. The expiry then moves to the previous business day and the delivery stays
the one implied by the tenor. Systems differ on this case; check it against your
reference before relying on it.

## Validation

As in fi-pricing, internal identities (put-call parity, delta identities, curve
repricing, calendar rules) plus an independent comparison with QuantLib in
`tests/test_quantlib_parity.py`:

| Area | QuantLib reference | Agreement |
|---|---|---|
| US settlement calendar, 1990-2100 | `UnitedStates(Settlement)` | every day identical |
| TARGET + US joint calendar, 1999-2100 | `JointCalendar` | every day identical |
| Business-day advance with end-of-month rule | `Calendar.advance` | 5,000 random cases identical |
| Spot and forward value dates, daily 2024-2027, 13 tenors | `FxSwapRateHelper` | all 18,993 identical |
| Curve implied by swap points, USD or EUR collateral | `FxSwapRateHelper` + `PiecewiseLogLinearDiscount` | same nodes, DFs to 1e-12* |
| Garman-Kohlhagen without settlement lags | `GarmanKohlagenProcess` + `AnalyticEuropeanEngine` | NPV 1e-15; delta, gamma, vega 1e-13; rho 1e-6** |
| Premium with spot and delivery lags | `blackFormula` on QuantLib curves | 1e-12 relative |
| Spot, forward and premium-adjusted deltas | `BlackDeltaCalculator` | 1e-14 |

\* With USD collateral the discount factors agree to 4e-16. With EUR collateral
QuantLib's bootstrap stops at its default accuracy and leaves about 2e-13 on its side;
this package reprices every quote to 1e-12 pips.

\** Rho is computed by finite differences through fi-pricing's risk layer and compared
with QuantLib's analytic rho.

The suite contains **129 tests**, 72 of them against QuantLib; the QuantLib module
skips itself when QuantLib is not installed.

## Installation

fi-pricing is not on PyPI, so install it first from its repository:

```bash
python -m pip install -e ../fixed-income-pricing-python   # or "fi-pricing @ git+<repo-url>"
python -m pip install -e ".[dev]"                          # core + tests
python -m pip install -e ".[dev,validation]"               # adds QuantLib for the parity suite
pytest
ruff check .
python examples/eurusd_vanilla.py
```

The CI installs fi-pricing from `github.com/<repository owner>/fixed-income-pricing-python`.
If the rates repository lives elsewhere, change `FI_PRICING` in
`.github/workflows/ci.yml`.

## License

MIT. See `LICENSE`.
