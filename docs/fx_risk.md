# FX market-quote risk and Vanna–Volga model diagnostics (v0.3)

The risk engine prices **today's value in the quote currency**. It uses a common
`FxForwardCurve`, a quote-driven `FxVolSurface` and dated options. The current
book instruments are `FxVanilla`, `FxBarrierOption` and `FxTouchOption`;
`FxPosition(trade, signed_quantity)` allows long and short exposures. Bare trades
are interpreted as one long contract, with the notional held on the trade. For
exotics, `vanna_volga` is the default; a constant-ATM Black–Scholes control is
also available with `exotic_model="black_scholes"`.

## Market coordinates and units

The surface is parametrized by quotes rather than model parameters. Each tenor
has ATM, 25-delta RR/BF and optionally 10-delta RR/BF. The butterfly remains
in the `SmileConvention`'s **market strangle or smile strangle** convention.

For each coordinate \(q_{T,i}\), the bump recalibrates its SABR tenor and
reprices the book with unchanged other tenors. `quote_risk[key].delta` means
\(\partial PV/\partial q_{T,i}\) where volatility quotes are **decimals** (so
+0.0001 is +1 basis point of volatility). `pv01` is that derivative times
0.0001 in quote currency. `gamma` is \(\partial^2 PV/\partial q_{T,i}^2\).
The quote bump used in the finite differences is separately recorded.

**Important**: Under the default `fit_ten_delta=False`, the 10-delta quotes are
*held out* as diagnostics of the 25-delta SABR fit. Their sensitivities are
therefore **zero by design**; this is not evidence that the market's extreme
wings carry no risk. Set `fit_ten_delta=True` when building the surface if those
quotes are to enter the pricing model, recognizing that the 25-delta and ATM
fit will no longer be exact.

The spot sensitivity is per unit of spot (e.g. EURUSD 1.085 → 1.086 is a
+0.001 scenario, *not* +0.001%). The central spot bump is a relative fraction
of the current spot. Base/quote rate curve shifts are in **basis points of
continuously compounded zero rates**. Both curves are bumped independently;
with `sticky_delta` the quote-coordinate smile is recalibrated at the new
forward and with `sticky_strike` it is held fixed in absolute strike.

## Spot risk: two explicit smile-dynamics assumptions

- `sticky_delta` (default): hold ATM/RR/BF for each tenor constant, and recompute
  delta strikes and fit the smile at each bumped spot or set of rate curves.
- `sticky_strike`: hold the **absolute-strike volatility function** from the
  reference quote scenario fixed when the forward changes. The Vanna–Volga
  25-delta hedging *strikes* are nonetheless recomputed from the new spot and
  that frozen volatility function, rather than held at their old coordinates.

These are instantaneous sensitivity conventions, not stochastic models for how
spot and volatility actually co-move. A barrier exactly on or within the spot
finite-difference grid raises instead of reporting a spurious smooth Greek.
A finite scenario that crosses a live barrier also raises using the underlying
barrier pricers; this module does **not** model realised barrier-trigger paths.

## P&L explain

For spot shock \(\Delta S\), quote shocks \(\Delta q_i\), base/quote curve
shocks \(\Delta b_c\) in bp, the implemented Taylor attribution is:

\[
\widehat{\Delta PV} = PV_S\Delta S + \tfrac12 PV_{SS}(\Delta S)^2
+ \sum_i\left(PV_{q_i}\Delta q_i + \tfrac12 PV_{q_iq_i}(\Delta q_i)^2\right)
+ \sum_c\left(PV_{b_c}\Delta b_c + \tfrac12 PV_{b_cb_c}(\Delta b_c)^2\right)
+ \sum_i PV_{Sq_i}\Delta S\Delta q_i.
\]

The **spot–quote mixed Greeks** are optional (`include_cross_spot_quote=True`)
and cost four additional full revaluations per quote. Cross-gammas between
quote nodes, between rate curves, and between rates and quote/spot **are not
included**. The report names the omitted terms explicitly and gives:

`realised_pnl = scenario_pv - base_pv`,
`residual = realised_pnl - explained_pnl`.

Even when all derivatives are computed perfectly, a larger residual can come
from the omitted cross terms and higher orders, **not just model error**.
For a finite market move the full revaluation remains authoritative.

## Vanna–Volga model-risk reporting

`inspect_model_quality(surface, exotic_trades)` returns:

- ATM/RR/BF quote RMSE and largest market-quote residual per tenor, in bp vol;
- the bounded SABR strike-grid butterfly check on each tenor;
- a **fixed forward-moneyness total-variance term-structure diagnostic**. This
  is not a comprehensive calendar-arbitrage test and has been renamed as such,
  while `FxVolSurface.calendar_violations` is a backward-compatible alias;
- Vanna–Volga 3×3 hedge matrix raw and **row-normalized** condition numbers,
  normalized singular values, hedge quantities, scaled Greek replication
  residual, and configurable weight/condition flags;
- the amount of **price clipping** in the Vanna–Volga output, when it reaches
  the implementation's payoff bounds. The clipping is disclosed, not hidden.

The hedge matrix is not regularized and its weights are **not silently changed**.
Row normalization reduces the dependence of its condition number on the
incompatible physical units of vega/vanna/volga. A low condition number is
necessary for numerically stable replication but does not certify trading
liquidity or continuous-hedge effectiveness.

## Reproducibility and test boundaries

Use `python examples/eurusd_smile_risk.py` with the v1.0 fixed-income dependency
installed. The added tests check repricing, quote units, sticky conventions,
linear/quadratic attribution, rho sensitivities, a near-barrier guard,
Vanna–Volga hedge replication and singular-hedge diagnostics. The existing
QuantLib tests remain optional: they are skipped when QuantLib is unavailable.

This is a **scenario/risk-attribution layer**, not a path simulation engine or a
guarantee of hedge effectiveness. It intentionally does not add new payoff
families or stochastic-volatility models.
