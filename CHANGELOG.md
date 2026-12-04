# Changelog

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
