# FX Pricing & Quantitative Risk Engine

An FX options library built on the rates package `fi-pricing`: the multi-currency
market, the FX date rules, Garman-Kohlhagen pricing with explicit dates, smiles quoted
in delta and fitted with SABR per tenor, and barrier and touch options priced in
Black-Scholes and by Vanna-Volga. Rates infrastructure is reused rather than rewritten;
what is FX-specific lives here.

## Scope (0.3)

Market and dates (0.1):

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

Smiles (0.2, `fx_pricing.delta`, `fx_pricing.smile`):

- **Delta conventions:** strike from delta and back for spot and forward deltas, with
  and without premium adjustment, and the ATM delta-neutral straddle and forward. A
  premium-adjusted call delta has two strikes; the market's is the one above the peak.
- **Smiles quoted in delta:** ATM, 25-delta and optionally 10-delta risk reversals and
  butterflies, quoted as market (broker) or smile strangles. `SmileConvention` holds a
  pair's conventions; the default is EURUSD's: spot delta up to one year and forward
  delta beyond, no premium adjustment, ATM delta-neutral straddle, market strangle.
- **SABR per tenor** with `beta = 1`, through fi-pricing's `calibrate_sabr_smile`. It
  matches the ATM and 25-delta quotes exactly: under the market convention the smile
  strangle is solved so that the fitted smile reprices the market strangle. The
  10-delta quotes are reported against the smile or, on request, fitted in least
  squares together with the others.
- **Surface:** total variance interpolated in time at fixed forward moneyness, flat
  volatility outside the pillars, smiles at any expiry with their delta strikes read on
  the smile itself, and a sampled **total-variance term-structure diagnostic**
  (not a general calendar-arbitrage certification).

Barriers and touches (0.2, `fx_pricing.barriers`, `fx_pricing.vanna_volga`):

- **Black-Scholes closed forms** (Reiner-Rubinstein) for the eight single barriers with
  rebates, one-touch paid at hit or at the delivery, and no-touch, with exact delta,
  gamma, vega, vanna and volga (forward-mode differentiation, no bumps).
- **Vanna-Volga** for the same options: the variant of QuantLib's
  `VannaVolgaBarrierEngine`, with the hedge cost weighted by the no-touch probability,
  extended to touch options; the Vanna-Volga smile of Castagna and Mercurio for
  vanillas. Dated trades take their pillars from the surface at their own expiry.

## New in v0.3: market-quote risk and model diagnostics

- `FxRiskEngine`: signed-book positions (`FxPosition`) and finite-difference
  **ATM/RR/BF25 and optional RR/BF10 risk per tenor**,
  with SABR recalibration after each quote bump; result includes PV01 in quote currency
  per +1 bp absolute volatility quote, first/second-order quote Greeks and base/quote
  curve rho per bp. Under the default 25-delta-only fit, 10-delta quote risk is
  identically zero by design (held-out data), **not** market wing risk.
- Spot delta/gamma with explicit **sticky-delta** (refit at unchanged delta quotes)
  or **sticky-strike** (freeze volatility at absolute strikes) conventions. Finite
  differences refuse to straddle an exotic's barrier discontinuity.
- `pnl_explain`: independent full revaluation of concurrent spot, quote and rates
  scenarios versus first/second-order approximation; optional spot–quote
  cross-gammas. Residual includes omitted cross terms and higher-order effects.
- `inspect_model_quality` and `hedge_diagnostics`: calibration accuracy, sampled
  SABR slice checks and total-variance diagnostics, plus normalized 3×3 VV hedge
  conditioning, singular values, Greek replication errors, and clipping alerts.
- **No change to the existing instrument-pricing methods** or to their historical
  quote conventions. No ad hoc VV hedge regularization or payoff expansion.

See [risk assumptions and units](docs/fx_risk.md) and run
`python examples/eurusd_smile_risk.py`.

## What comes from fi-pricing

- `DiscountCurve` with log-linear discount factors, the TARGET holiday rules and month
  arithmetic;
- Black-76 and its Greeks;
- the SABR expansion, its calibration (`calibrate_sabr_smile`) and its butterfly check;
- OIS bootstrap and compounded overnight rates, to build each currency's curve on its
  own calendar (`examples/eurusd_vanilla.py` builds SOFR and ESTR curves this way);
- bump-and-reprice risk: the rho in each currency is `parallel_curve_risk` on that
  currency's curve.

## Not yet

- ON and TN swap points: the curve between today and the spot date is interpolated;
- calendars other than EUR and USD;
- double barriers and double no-touch, discrete monitoring, touch payouts in the base
  currency;
- local-stochastic volatility and Monte Carlo;
- the three-factor rates-FX hybrid for long-dated FX;
- stochastic spot/smile co-dynamics or discrete-barrier state evolution (the risk
  layer currently uses instantaneous sticky-strike / sticky-delta scenarios).

## A date rule to confirm

Month and year option tenors fix the delivery from the spot date and expire on the
latest business day of both currencies whose spot date is the delivery. For EURUSD that
day does not exist for about 3% of trade dates, always because the natural expiry is a
US holiday. The expiry then moves to the previous business day and the delivery stays
the one implied by the tenor. Systems differ on this case; check it against your
reference before relying on it.

## Modelling choices to know

**10-delta quotes.** SABR with `beta = 1` has three parameters, and EURUSD quotes
usually carry a fatter 10-delta wing than it can produce: fitted exactly on the ATM and
25-delta quotes, the smile in `examples/eurusd_smile_barriers.py` misses the 10-delta
risk reversals and butterflies by 8 to 17 basis points of volatility. That is the
default, because the ATM and 25-delta quotes are the liquid ones and the pillars of
Vanna-Volga. `fit_ten_delta=True` fits all five quotes in least squares instead; the
errors then spread over all of them, ATM included. Either way every quote's error is
in the calibration result.

**Short tenors.** fi-pricing bounds the SABR vol-of-vol at 5. With `beta = 1` the
vol-of-vol needed for a given smile grows like one over the square root of the expiry,
so a strongly convex one-week smile can need more. The fit is then the best one within
the bound, and its errors show it.

**Barriers with dates.** The closed forms take the spot, the time to expiry and the
discount factors of both currencies from the spot date to the delivery. With them the
forward is the forward to the delivery and discounting gives the premium on the spot
date, so a barrier that cannot be reached prices exactly as the Garman-Kohlhagen
premium of the same vanilla. The spot is monitored as if it drifted at a constant rate
up to the expiry, and payments at the hit are discounted at a constant rate: the usual
approximations of these formulas.

**Vanna-Volga against QuantLib.** The option's vega, vanna and volga are exact
derivatives here. QuantLib bumps the volatility by one basis point with one-sided
differences, which leaves errors of the order of 1% in its vega and volga when volga
is large relative to vega; its barrier prices move by up to 4e-5 per unit of notional
(0.4 EURUSD pips) in the validation grid. With QuantLib's bumps swapped in, the two
implementations agree within 6e-7, the accuracy of QuantLib's implied volatility. Two
further differences are deliberate: a knock-out with a rebate is capped at the vanilla
plus the rebate (QuantLib caps it at the vanilla alone), and the rebate of a knock-in,
paid at the delivery if the option never knocks in, is priced as a Vanna-Volga no-touch
(QuantLib subtracts a knock-out that pays it at the hit).

## Validation

As in fi-pricing, internal identities (put-call parity, delta identities, curve
repricing, calendar rules, in-out and touch parities, smile repricing) plus an
independent comparison with QuantLib in `tests/test_quantlib_parity.py` and
`tests/test_quantlib_parity_exotics.py`:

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
| Deltas from strikes, four conventions, 1,920 cases | `BlackDeltaCalculator.deltaFromStrike` | 9e-16 |
| Strikes from deltas, 1,534 cases | `BlackDeltaCalculator.strikeFromDelta` | 1.2e-9 relative; premium-adjusted 3e-11*** |
| ATM strikes, delta-neutral and forward | `BlackDeltaCalculator.atmStrike` | identical |
| Eight barrier types with rebates, rates down to -0.5%, 6,912 cases | `AnalyticBarrierEngine` | 1.9e-14 |
| One-touch at hit and at expiry, no-touch, 648 cases | `AnalyticDigitalAmericanEngine`, `AnalyticDigitalAmericanKOEngine` | 2.6e-15; at-hit delta 7e-14, gamma 8e-12 |
| Vanna-Volga barriers with QuantLib's bumps, 3,888 cases | `VannaVolgaBarrierEngine` | 5.6e-7**** |
| Vanna-Volga barriers with exact greeks, 216 cases | `VannaVolgaBarrierEngine` | 4.1e-5 (its bumps, see above) |
| Vanna-Volga vanilla smile, 144 cases | `VannaVolgaBarrierEngine` (knocked-in branch) | 5.6e-7**** |

\* With USD collateral the discount factors agree to 4e-16. With EUR collateral
QuantLib's bootstrap stops at its default accuracy and leaves about 2e-13 on its side;
this package reprices every quote to 1e-12 pips.

\** Rho is computed by finite differences through fi-pricing's risk layer and compared
with QuantLib's analytic rho.

\*** QuantLib's inverse normal (Acklam's approximation) is accurate to about 3e-9 and its
premium-adjusted search stops at 1e-10; the strikes here reproduce their deltas to 1e-14.

\**** QuantLib inverts the Vanna-Volga vanilla price to an accuracy of 1e-6 in standard
deviation, and its one-basis-point bumps amplify the rounding of the barrier price.

Two further independent checks:

- **50-digit arithmetic** (`tests/test_high_precision.py`, with mpmath): the barrier
  closed forms agree with a 50-digit evaluation of the same formulas to 6e-16 per unit
  of notional over 768 cases, including low-volatility, long-dated cases with a large
  carry where QuantLib's own value is off by up to 4e-9; touch probabilities agree to
  2e-13 relative, down to probabilities of 1e-152.
- **A published example** (`tests/test_published_examples.py`): EURPLN one month on
  12 August 2009, from Janek (2011, table 5.1). From the dates (expiry 10 September,
  delivery 14 September) to the delta strikes and the Vanna-Volga prices of the
  10-delta options, the library agrees with the printed values to one or two units of
  their fifth decimal; the source does not state every day count.

The v0.2 suite contained 477 tests, 249 of them against QuantLib and 16 against
50-digit arithmetic; v0.3 adds dedicated quote-risk/model-diagnostic tests.
Optional modules skip themselves when QuantLib or mpmath is not installed.
The Python 3.10–3.12 CI is configured to run both tests and Ruff, including the
QuantLib parity suites where its optional installation succeeds.

## Installation

fi-pricing is not on PyPI, so install it first from its repository:

```bash
python -m pip install -e ../fixed-income-pricing-risk-engine   # or "fi-pricing @ git+<repo-url>"
python -m pip install -e ".[dev]"                          # core + tests
python -m pip install -e ".[dev,validation]"               # adds QuantLib and mpmath
pytest
ruff check .
python examples/eurusd_vanilla.py
python examples/eurusd_smile_barriers.py
python examples/eurusd_smile_risk.py
```

The CI installs fi-pricing from the renamed
`github.com/<repository owner>/fixed-income-pricing-risk-engine` repository.
It defaults to the `main` branch; set the GitHub Actions variable
`FI_PRICING_REF` to a reviewed commit SHA/release tag for reproducible runs.
If the rates repository is under a different GitHub owner, edit
`FI_PRICING_REPO` in `.github/workflows/ci.yml`.

## License

MIT. See `LICENSE`.
