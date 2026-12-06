# Changelog

## 0.3.0

- Introduced `FxPosition` for signed long/short positions and `FxRiskEngine`
  for market-quote ATM/RR/BF sensitivity, per-tenor
  SABR recalibration, sticky-delta/sticky-strike spot risk, parallel base/quote
  curve rho, gamma and optional spot–quote cross-gammas.
- Added simultaneous full-scenario repricing and residual-based Taylor P&L
  attribution for vanilla, barrier and touch portfolios.
- Added model-quality reporting for quoted smile fit, surface term-structure
  diagnostics, Vanna–Volga hedge conditioning/replication and explicit exposure
  of price-clipping adjustments. Pricing and hedge methodology unchanged.
- Renamed the fixed-moneyness check as
  `total_variance_term_structure_violations`; preserved the original
  `calendar_violations()` method as a backward-compatible alias.
- Updated CI dependency URL to `fixed-income-pricing-risk-engine`, with optional
  pinning by `FI_PRICING_REF`; added user guide, synthetic example and tests.

## 0.2.0

Smiles quoted in delta, SABR per tenor, barrier and touch options.

- delta conventions: deltas, strikes from deltas and ATM strikes for spot and forward
  deltas, with and without premium adjustment, ATM delta-neutral straddle and forward
  (`fx_pricing.delta`);
- smiles quoted as ATM, risk reversals and butterflies (25-delta, optionally 10-delta),
  with market or smile strangles and per-pair conventions; SABR with `beta = 1` per
  tenor through fi-pricing's `calibrate_sabr_smile`, exact on the ATM and 25-delta
  quotes, with the error of every quote reported and an optional least-squares fit of
  the 10-delta quotes (`fx_pricing.smile`);
- volatility surface: total variance interpolated at fixed forward moneyness, smiles at
  any expiry with their delta strikes read on the smile, check of calendar arbitrage;
- Black-Scholes closed forms for single barriers with rebates, one-touch (at hit or at
  delivery) and no-touch, with exact greeks; dated trades priced with the forward to
  the delivery and the premium on the spot date (`fx_pricing.barriers`);
- Vanna-Volga for barrier and touch options, after QuantLib's `VannaVolgaBarrierEngine`
  but with exact greeks, and the Castagna-Mercurio smile for vanillas
  (`fx_pricing.vanna_volga`);
- comparison with QuantLib extended to all of the above, a 50-digit check of the closed
  forms (mpmath joins the `validation` extra) and a published EURPLN example;
- new example: `examples/eurusd_smile_barriers.py`.

## 0.1.0

First layer of the FX library, built on fi-pricing 1.0.

- FX settlement calendars: TARGET (from fi-pricing), US settlement and joint calendars,
  with business-day `advance` and the end-of-month rule;
- FX date rules: spot dates, forward value dates for spot-starting tenors, option expiry
  and delivery dates;
- multi-currency market: curves keyed by currency and collateral, the curve implied by FX
  swap points, FX forwards by covered interest parity and the implied cross-currency basis;
- Garman-Kohlhagen with variance to expiry, discounting to delivery and premium on the
  spot date, with forward, spot and premium-adjusted deltas, spot gamma and vega;
- independent comparison with QuantLib (`validation` extra, run in CI).
