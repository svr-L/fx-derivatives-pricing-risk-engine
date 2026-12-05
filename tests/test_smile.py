"""Delta-quoted smiles, SABR per tenor and the volatility surface."""

import math
from datetime import date

import numpy as np
import pytest
from fi_pricing.sabr import SABRParams, calibrate_sabr_smile, sabr_lognormal_vol
from fi_pricing.term_structure import DiscountCurve

from fx_pricing import (
    DeltaQuotes,
    FxForwardCurve,
    FxPair,
    FxSmile,
    FxVolSurface,
    SabrSmile,
    SmileConvention,
    black_price,
    calibrate_smile,
    delta_from_strike,
    strike_from_delta,
)

SPOT, RD, RF = 1.0850, 0.043, 0.021


def _inputs(tau):
    dd, fd = math.exp(-RD * tau), math.exp(-RF * tau)
    return SPOT * fd / dd, tau, fd


def _market_strangle_price(fwd, tau, base_df, delta_type, atm, bf, vol_of):
    """Strangle of the 25-delta strikes at sigma_ATM + BF, priced with vol_of(strike)."""
    v = atm + bf
    kc = strike_from_delta(0.25, fwd, v, tau, delta_type=delta_type, base_df=base_df)
    kp = strike_from_delta(-0.25, fwd, v, tau, delta_type=delta_type, base_df=base_df)
    return (black_price(fwd, kc, tau, vol_of(kc), is_call=True)
            + black_price(fwd, kp, tau, vol_of(kp), is_call=False))


@pytest.mark.parametrize("tau,delta_type", [(1 / 12, "spot"), (1.0, "spot"), (2.0, "forward"),
                                            (1.0, "spot_pa"), (3.0, "forward_pa")])
@pytest.mark.parametrize("rr", [-0.009, 0.0, 0.012])
def test_one_wing_smiles_match_the_quotes_exactly(tau, delta_type, rr):
    fwd, tau, base_df = _inputs(tau)
    atm, bf = 0.08, 0.0025
    for strangle in ("smile", "market"):
        c = calibrate_smile(fwd, tau, base_df, atm=atm, wings=[(0.25, rr, bf)],
                            delta_type=delta_type, strangle=strangle)
        smile = SabrSmile(fwd, tau, base_df, delta_type, "dns", c.sabr)
        assert abs(c.atm_error) < 1e-10 and c.rmse < 1e-10
        # read the quotes back from the smile itself
        kc, kp = smile.strike_from_delta(0.25), smile.strike_from_delta(-0.25)
        assert delta_from_strike(kc, fwd, smile.vol(kc), tau, is_call=True,
                                 delta_type=delta_type, base_df=base_df) == pytest.approx(0.25)
        assert smile.vol(kc) - smile.vol(kp) == pytest.approx(rr, abs=1e-10)
        if strangle == "smile":
            assert 0.5 * (smile.vol(kc) + smile.vol(kp)) - atm == pytest.approx(bf, abs=1e-10)
        else:
            quoted = _market_strangle_price(fwd, tau, base_df, delta_type, atm, bf,
                                            lambda k: atm + bf)
            on_smile = _market_strangle_price(fwd, tau, base_df, delta_type, atm, bf, smile.vol)
            assert on_smile == pytest.approx(quoted, rel=1e-10)
            # without a risk reversal the two conventions coincide
            if rr == 0.0:
                assert c.smile_strangles[0.25] == pytest.approx(bf, abs=1e-10)
            else:
                assert c.smile_strangles[0.25] != pytest.approx(bf, abs=1e-6)


def test_smile_convention_is_calibrate_sabr_smile_on_the_delta_points():
    fwd, tau, base_df = _inputs(0.5)
    wings = [(0.25, -0.0085, 0.0026), (0.10, -0.0158, 0.0085)]
    c = calibrate_smile(fwd, tau, base_df, atm=0.078, wings=wings, delta_type="spot",
                        strangle="smile", fit_ten_delta=True)
    strikes, vols = [], []
    for d, rr, bf in wings:
        for sign in (1, -1):
            v = 0.078 + bf + sign * 0.5 * rr
            strikes.append(strike_from_delta(sign * d, fwd, v, tau, delta_type="spot",
                                             base_df=base_df))
            vols.append(v)
    strikes.append(fwd * math.exp(0.5 * 0.078**2 * tau))
    vols.append(0.078)
    order = np.argsort(strikes)
    direct = calibrate_sabr_smile(fwd, tau, list(np.array(strikes)[order]),
                                  list(np.array(vols)[order]), beta=1.0)
    for name in ("alpha", "rho", "nu"):
        assert getattr(c.sabr, name) == pytest.approx(getattr(direct.params, name), rel=1e-6)


def test_ten_delta_market_quotes_are_a_least_squares_fit():
    fwd, tau, base_df = _inputs(1.0)
    wings = [(0.25, -0.0095, 0.0028), (0.10, -0.0176, 0.0093)]
    c = calibrate_smile(fwd, tau, base_df, atm=0.08, wings=wings, delta_type="spot",
                        fit_ten_delta=True)
    errors = np.array([c.atm_error, *c.risk_reversal_errors.values(), *c.butterfly_errors.values()])
    assert c.rmse == pytest.approx(float(np.sqrt(np.mean(errors**2))))
    assert c.rmse < 5e-4  # five quotes, three parameters: a few basis points of vol

    # the parameters minimise the sum of squared quote errors
    def sse(p):
        smile = SabrSmile(fwd, tau, base_df, "spot", "dns", p)
        k_atm = fwd * math.exp(0.5 * 0.08**2 * tau)
        out = [smile.vol(k_atm) - 0.08]
        for d, rr, bf in wings:
            kc, kp = smile.strike_from_delta(d), smile.strike_from_delta(-d)
            out.append(smile.vol(kc) - smile.vol(kp) - rr)
            v = 0.08 + bf
            mkc = strike_from_delta(d, fwd, v, tau, delta_type="spot", base_df=base_df)
            mkp = strike_from_delta(-d, fwd, v, tau, delta_type="spot", base_df=base_df)
            quoted = (black_price(fwd, mkc, tau, v, is_call=True)
                      + black_price(fwd, mkp, tau, v, is_call=False))
            priced = (black_price(fwd, mkc, tau, smile.vol(mkc), is_call=True)
                      + black_price(fwd, mkp, tau, smile.vol(mkp), is_call=False))
            vega = sum(fwd * math.sqrt(tau) * math.exp(-0.5 * x * x) / math.sqrt(2 * math.pi)
                       for x in (math.log(fwd / mkc) / (v * math.sqrt(tau)) + 0.5 * v
                                 * math.sqrt(tau),
                                 math.log(fwd / mkp) / (v * math.sqrt(tau)) + 0.5 * v
                                 * math.sqrt(tau)))
            out.append((priced - quoted) / vega)
        return float(np.sum(np.square(out)))

    best = sse(c.sabr)
    assert best == pytest.approx(5 * c.rmse**2, rel=1e-6)
    for name, h in (("alpha", 1e-5), ("rho", 1e-4), ("nu", 1e-4)):
        for sign in (1, -1):
            p = SABRParams(**{**c.sabr.__dict__, name: getattr(c.sabr, name) + sign * h})
            assert sse(p) >= best * (1 - 1e-9)


@pytest.mark.parametrize("strangle", ["market", "smile"])
def test_ten_delta_quotes_are_reported_but_not_fitted_by_default(strangle):
    fwd, tau, base_df = _inputs(1.0)
    wing25, wing10 = (0.25, -0.0095, 0.0028), (0.10, -0.0176, 0.0093)
    both = calibrate_smile(fwd, tau, base_df, atm=0.08, wings=[wing25, wing10],
                           delta_type="spot", strangle=strangle)
    alone = calibrate_smile(fwd, tau, base_df, atm=0.08, wings=[wing25], delta_type="spot",
                            strangle=strangle)
    assert both.sabr == alone.sabr and not both.fit_ten_delta
    assert abs(both.atm_error) < 1e-10
    assert abs(both.risk_reversal_errors[0.25]) < 1e-10
    assert abs(both.butterfly_errors[0.25]) < 1e-10
    # these quotes have a fatter 10-delta wing than SABR with beta = 1 can produce
    assert abs(both.risk_reversal_errors[0.10]) > 5e-4 and abs(both.butterfly_errors[0.10]) > 5e-4
    assert {p.label for p in both.points} == {"10P", "25P", "ATM", "25C", "10C"}
    fitted = calibrate_smile(fwd, tau, base_df, atm=0.08, wings=[wing25, wing10],
                             delta_type="spot", strangle=strangle, fit_ten_delta=True)
    assert fitted.rmse < both.rmse
    assert both.arbitrage.passed and fitted.arbitrage.passed


def test_forward_atm_and_validation():
    fwd, tau, base_df = _inputs(0.5)
    c = calibrate_smile(fwd, tau, base_df, atm=0.07, wings=[(0.25, 0.004, 0.002)],
                        delta_type="forward", atm_type="forward")
    assert sabr_lognormal_vol(fwd, fwd, tau, c.sabr) == pytest.approx(0.07, abs=1e-12)
    with pytest.raises(ValueError, match="25-delta wing is required"):
        calibrate_smile(fwd, tau, base_df, atm=0.07, wings=[(0.10, 0.0, 0.01)],
                        delta_type="spot")
    with pytest.raises(ValueError, match="non-positive volatility"):
        calibrate_smile(fwd, tau, base_df, atm=0.02, wings=[(0.25, -0.06, 0.0)],
                        delta_type="spot", strangle="smile")
    with pytest.raises(ValueError, match="unknown strangle"):
        calibrate_smile(fwd, tau, base_df, atm=0.07, wings=[(0.25, 0.0, 0.0)],
                        delta_type="spot", strangle="broker")


# --------------------------------------------------------------------------- dated smiles

VD = date(2025, 1, 2)
PAIR = FxPair("EUR", "USD")
NODES = (0, 30, 91, 182, 365, 730, 1095, 1826, 2557)


def _curve(rate):
    return DiscountCurve.from_discount_factors(
        NODES, [math.exp(-rate(d / 365) * d / 365) for d in NODES], VD)


FC = FxForwardCurve(PAIR, VD, SPOT, _curve(lambda t: 0.021 + 0.004 * (1 - math.exp(-t / 4))),
                    _curve(lambda t: 0.043 - 0.006 * (1 - math.exp(-t / 3))))
QUOTES = [
    DeltaQuotes("1M", 0.0735, -0.0060, 0.0021),
    DeltaQuotes("3M", 0.0760, -0.0075, 0.0024, -0.0138, 0.0078),
    DeltaQuotes("1Y", 0.0800, -0.0095, 0.0028),
    DeltaQuotes("2Y", 0.0820, -0.0100, 0.0030),
]


@pytest.fixture(scope="module")
def surface():
    return FxVolSurface.from_quotes(QUOTES, FC)


def test_convention_delta_types():
    conv = SmileConvention()
    one_year = PAIR.value_date(VD, "1Y")
    assert conv.delta_type_for(PAIR, VD, one_year) == "spot"
    assert conv.delta_type_for(PAIR, VD, date(2026, 1, 7)) == "forward"
    assert SmileConvention(premium_adjusted=True).delta_type_for(PAIR, VD, one_year) == "spot_pa"
    with pytest.raises(ValueError, match="premium_adjusted"):
        SmileConvention(delta_type="spot_pa")
    with pytest.raises(ValueError, match="10-delta wing needs both"):
        DeltaQuotes("1M", 0.07, 0.0, 0.002, rr10=0.0)


def test_pillar_smiles_carry_dates_and_conventions(surface):
    assert [s.quotes.tenor for s in surface.smiles] == ["1M", "3M", "1Y", "2Y"]
    for s in surface.smiles:
        expiry, delivery = PAIR.option_dates(VD, s.quotes.tenor)
        assert (s.expiry, s.delivery) == (expiry, delivery)
        assert s.forward == FC.forward(delivery)
        assert s.tau == (expiry - VD).days / 365
        assert s.delta_type == ("forward" if s.quotes.tenor == "2Y" else "spot")
        assert surface.smile(expiry, delivery) is s
    one_month = surface.smiles[0]
    assert one_month.calibration.rmse < 1e-10
    k = one_month.atm_strike()
    assert one_month.vol(k) == pytest.approx(0.0735, abs=1e-12)
    pillars = one_month.vanna_volga_pillars()
    points = {p.label: p for p in one_month.calibration.points}
    assert pillars.call_strike == pytest.approx(points["25C"].strike, rel=1e-12)
    assert pillars.put_vol == pytest.approx(points["25P"].vol, abs=1e-12)


def test_surface_interpolates_total_variance_at_fixed_moneyness(surface):
    a, b = surface.smiles[1], surface.smiles[2]  # 3M and 1Y
    expiry = date(2025, 8, 15)
    smile = surface.smile(expiry)
    assert smile.delivery == PAIR.spot_date(expiry)
    assert smile.delta_type == "spot"
    w = (smile.tau - a.tau) / (b.tau - a.tau)
    for k in (-0.08, -0.02, 0.0, 0.03, 0.09):
        strike = smile.forward * math.exp(k)
        va = a.vol(a.forward * math.exp(k))
        vb = b.vol(b.forward * math.exp(k))
        expected = math.sqrt(((1 - w) * va**2 * a.tau + w * vb**2 * b.tau) / smile.tau)
        assert smile.vol(strike) == pytest.approx(expected, rel=1e-14)
    # flat volatility at fixed moneyness outside the pillars
    early = surface.smile(date(2025, 1, 10))
    late = surface.smile(date(2028, 6, 1))
    first, last = surface.smiles[0], surface.smiles[-1]
    for k in (-0.05, 0.0, 0.05):
        assert early.vol(early.forward * math.exp(k)) == pytest.approx(
            first.vol(first.forward * math.exp(k)), rel=1e-14)
        assert late.vol(late.forward * math.exp(k)) == pytest.approx(
            last.vol(last.forward * math.exp(k)), rel=1e-14)
    assert late.delta_type == "forward"


def test_interpolated_smile_reads_deltas_on_itself(surface):
    smile = surface.smile(date(2025, 6, 20))
    for delta in (0.25, -0.25, 0.1, -0.1):
        k = smile.strike_from_delta(delta)
        assert delta_from_strike(k, smile.forward, smile.vol(k), smile.tau, is_call=delta > 0,
                                 delta_type=smile.delta_type, base_df=smile.base_df) == (
            pytest.approx(delta, abs=1e-12))
    k_atm = smile.atm_strike()
    assert k_atm == pytest.approx(smile.forward * math.exp(0.5 * smile.vol(k_atm) ** 2
                                                           * smile.tau), rel=1e-14)


def test_calendar_violations(surface):
    assert surface.calendar_violations() == []
    bad = FxVolSurface.from_quotes([DeltaQuotes("3M", 0.09, -0.006, 0.002),
                                    DeltaQuotes("6M", 0.06, -0.006, 0.002)], FC)
    violations = bad.calendar_violations()
    assert violations and all(v.total_variance_after < v.total_variance_before
                              for v in violations)
    assert {(v.tenor_before, v.tenor_after) for v in violations} == {("3M", "6M")}


def test_surface_validation(surface):
    with pytest.raises(ValueError, match="same expiry"):
        FxVolSurface(FC, (surface.smiles[0], surface.smiles[0]))
    with pytest.raises(ValueError, match="after the valuation date"):
        surface.smile(VD)
    assert isinstance(surface.smiles[0], FxSmile)
