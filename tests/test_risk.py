"""FX market-quote risk: units, finite differences and model diagnostics."""

import math
from datetime import date

import pytest
from fi_pricing.term_structure import DiscountCurve

from fx_pricing import (
    DeltaQuotes,
    FxBarrierOption,
    FxForwardCurve,
    FxPair,
    FxPosition,
    FxRiskEngine,
    FxTouchOption,
    FxVanilla,
    FxVolSurface,
    QuoteKey,
    VannaVolgaPillars,
    hedge_diagnostics,
    inspect_model_quality,
)

VD = date(2025, 1, 2)
PAIR = FxPair("EUR", "USD")
SPOT = 1.085
NODES = (0, 30, 91, 182, 365, 730, 1095)


def _curve(rate):
    return DiscountCurve.from_discount_factors(
        NODES, [math.exp(-rate * d / 365.0) for d in NODES], VD)


@pytest.fixture(scope="module")
def surface():
    fc = FxForwardCurve(PAIR, VD, SPOT, _curve(.021), _curve(.043))
    return FxVolSurface.from_quotes([
        DeltaQuotes("3M", .076, -.0075, .0024, -.0138, .0078),
        DeltaQuotes("6M", .078, -.0085, .0026),
    ], fc)


def vanilla():
    return FxVanilla.from_tenor(PAIR, VD, "3M", 1.10, notional=1e6)


def barrier():
    return FxBarrierOption.from_tenor(PAIR, VD, "6M", 1.10, 1.16, "up_out", notional=1e6)


def touch():
    return FxTouchOption.from_tenor(PAIR, VD, "3M", 1.17, "up", payout=1e5)


def test_quote_keys_and_recalibration(surface):
    e = FxRiskEngine([vanilla()], surface)
    assert QuoteKey("3M", "rr10") in e.quote_keys
    assert QuoteKey("6M", "rr10") not in e.quote_keys
    assert len(e.quote_keys) == 8
    p0 = e.price()
    assert e.price(quote_shifts={QuoteKey("3M", "atm"): .0001}) != p0
    assert e.price(quote_shifts={QuoteKey("3M", "rr25"): .0001}) != p0
    # 10-delta quotes are diagnostics only under the default 25-delta SABR fit.
    assert e.price(quote_shifts={QuoteKey("3M", "rr10"): .0001}) == pytest.approx(p0)
    with pytest.raises(ValueError, match="no quoted surface node"):
        e.price(quote_shifts={QuoteKey("6M", "rr10"): .0001})
    with pytest.raises(ValueError, match="ATM volatility must be positive"):
        e.price(quote_shifts={QuoteKey("3M", "atm"): -.1})


@pytest.mark.parametrize("rule", ["sticky_delta", "sticky_strike"])
def test_spot_rule_and_risk_central_differences(surface, rule):
    e = FxRiskEngine([vanilla()], surface, spot_rule=rule)
    r = e.risk(include_rates=False, include_cross_spot_quote=True)
    h = r.spot_bump
    assert r.spot_delta == pytest.approx(
        (e.price(spot_change=h) - e.price(spot_change=-h)) / (2*h), rel=1e-12)
    assert r.spot_gamma > 0
    assert len(r.quote_risk) == 8
    assert all(math.isfinite(q.delta) and math.isfinite(q.gamma)
               for q in r.quote_risk.values())
    key = QuoteKey("3M", "atm")
    assert r.quote_risk[key].pv01 == pytest.approx(r.quote_risk[key].delta * 1e-4)
    shock = .7 * h
    x = e.pnl_explain(r, spot_change=shock, quote_shifts={key: .00008})
    assert x.realised_pnl == pytest.approx(x.scenario_pv - x.base_pv)
    assert x.residual == pytest.approx(x.realised_pnl - x.explained_pnl)
    assert abs(x.residual) < 1.0  # USD, on 1mm EUR vanilla with small market moves


def test_sticky_strike_keeps_volatility_at_a_fixed_strike(surface):
    e = FxRiskEngine([vanilla()], surface, spot_rule="sticky_strike")
    _, shocked = e._scenario(spot_change=.01)
    strike = 1.14
    expiry, delivery = PAIR.option_dates(VD, "3M")
    assert shocked.vol(expiry, strike, delivery) == pytest.approx(
        surface.vol(expiry, strike, delivery), abs=0.0)
    sd = FxRiskEngine([vanilla()], surface, spot_rule="sticky_delta")
    _, new_smile = sd._scenario(spot_change=.01)
    assert abs(new_smile.vol(expiry, strike, delivery) -
               surface.vol(expiry, strike, delivery)) > 1e-7


def test_joint_scenarios_rates_and_pnl_attribution(surface):
    e = FxRiskEngine([vanilla()], surface)
    r = e.risk()
    assert set(r.rate_risk) == {"base", "quote"}
    assert r.rate_risk["base"].delta_per_bp != 0.0
    assert r.rate_risk["quote"].delta_per_bp != 0.0
    scenario = e.pnl_explain(r, spot_change=.00004,
                             quote_shifts={QuoteKey("3M", "atm"): .00008},
                             base_rate_bp=.1, quote_rate_bp=-.1)
    assert math.isfinite(scenario.realised_pnl)
    assert abs(scenario.residual) < 2.0
    with pytest.raises(ValueError, match="excludes rate risk"):
        e.pnl_explain(e.risk(include_rates=False), base_rate_bp=1)


def test_barrier_touch_full_revaluation_and_crossing_guard(surface):
    for trade in (barrier(), touch()):
        e = FxRiskEngine([trade], surface)
        val = e.price()
        assert val > 0.0
        assert math.isfinite(e.price(spot_change=.0001))
        k = QuoteKey("6M" if isinstance(trade, FxBarrierOption) else "3M", "bf25")
        assert math.isfinite(e.price(quote_shifts={k: .0001}))
    near = FxBarrierOption.from_tenor(PAIR, VD, "6M", 1.10, SPOT + .00001,
                                      "up_out", notional=1e5)
    with pytest.raises(ValueError, match="touches a barrier"):
        FxRiskEngine([near], surface).risk(include_rates=False)


def test_exotics_quality_and_hedge_diagnostics(surface):
    report = inspect_model_quality(surface, [barrier(), touch()],
                                   quote_fit_tolerance_bp_vol=100)
    assert len(report.slices) == 2
    assert len(report.exotics) == 2
    for x in report.exotics:
        assert x.hedge.relative_replication_error < 1e-10
        assert x.hedge.scaled_condition_number >= 1.0
        assert math.isfinite(x.premium)
    # Pillars collapsing around ATM lead to an ill-conditioned Greek matrix.
    degenerate = VannaVolgaPillars(1.08499999, .08, 1.085, .08,
                                   1.08500001, .08)
    diag = hedge_diagnostics(SPOT, .5, .98, .99, degenerate,
                             condition_limit=100)
    assert not diag.well_conditioned
    assert not diag.passed


def test_bad_inputs(surface):
    with pytest.raises(ValueError, match="spot_rule"):
        FxRiskEngine([vanilla()], surface, spot_rule="sticky_forward")
    with pytest.raises(ValueError, match="at least one"):
        FxRiskEngine([], surface)
    with pytest.raises(ValueError, match="finite-difference bumps"):
        FxRiskEngine([vanilla()], surface).risk(quote_bump=0)


def test_fitted_ten_delta_creates_real_quote_exposure(surface):
    fc = surface.forward_curve
    fitted = FxVolSurface.from_quotes([s.quotes for s in surface.smiles], fc,
                                      fit_ten_delta=True)
    trade = FxVanilla.from_tenor(PAIR, VD, "3M", 1.14, notional=1e6)
    e = FxRiskEngine([trade], fitted)
    key = QuoteKey("3M", "rr10")
    assert abs(e.price(quote_shifts={key: .0001}) - e.price()) > .1


def test_barrier_risk_and_pnl_remain_consistent_for_small_shocks(surface):
    engine = FxRiskEngine([barrier()], surface)
    report = engine.risk(include_rates=False)
    assert math.isfinite(report.spot_delta)
    assert QuoteKey("6M", "bf25") in report.quote_risk
    x = engine.pnl_explain(report, spot_change=2e-5,
                           quote_shifts={QuoteKey("6M", "bf25"): 2e-5})
    assert abs(x.residual) < 2.0
    assert x.realised_pnl == pytest.approx(x.scenario_pv - report.pv)


def test_signed_book_positions_and_risk_cancel(surface):
    trade = vanilla()
    single = FxRiskEngine([trade], surface)
    book = FxRiskEngine([FxPosition(trade, 3.0), FxPosition(trade, -3.0)], surface)
    assert book.price() == pytest.approx(0.0, abs=1e-10)
    assert book.price(spot_change=.0001) == pytest.approx(0.0, abs=1e-10)
    assert FxRiskEngine([FxPosition(trade, -2.0)], surface).price() == pytest.approx(
        -2.0 * single.price())
    with pytest.raises(ValueError, match="finite"):
        FxPosition(trade, math.inf)
