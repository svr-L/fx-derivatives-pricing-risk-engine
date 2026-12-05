"""Closed forms against a 50-digit evaluation of the same formulas.

QuantLib (``test_quantlib_parity_exotics.py``) confirms the formulas; this module
confirms that they are evaluated accurately, including low-volatility, long-dated cases
with a large carry where the powers ``(H/S)^(2 mu)`` are huge and multiply tiny normal
probabilities. There QuantLib itself loses digits: at a volatility of 4% over five years
with rates of -0.5% and 3.5% its down-and-out put is off by 4e-9.

Skipped when mpmath is not installed (``pip install -e ".[validation]"``).
"""

import itertools

import pytest

mp = pytest.importorskip("mpmath")

from fx_pricing import barrier_price, one_touch_price, touch_probability  # noqa: E402

mp.mp.dps = 50
SPOT = 1.0850


def _reference(s, k, h, tau, rd, rf, vol, is_call, bt, rebate):
    s, k, h, tau, rd, rf, vol, rebate = map(mp.mpf, (s, k, h, tau, rd, rf, vol, rebate))
    n = mp.ncdf
    sd = vol * mp.sqrt(tau)
    dd, fd = mp.e ** (-rd * tau), mp.e ** (-rf * tau)
    mu = (rd - rf) / vol**2 - mp.mpf(1) / 2
    mus, hs = (1 + mu) * sd, h / s

    def a(p):
        x1 = mp.log(s / k) / sd + mus
        return p * (s * fd * n(p * x1) - k * dd * n(p * (x1 - sd)))

    def b(p):
        x2 = mp.log(s / h) / sd + mus
        return p * (s * fd * n(p * x2) - k * dd * n(p * (x2 - sd)))

    def c(e, p):
        y1 = mp.log(h * hs / k) / sd + mus
        return p * (s * fd * hs ** (2 * mu + 2) * n(e * y1) - k * dd * hs ** (2 * mu)
                    * n(e * (y1 - sd)))

    def d(e, p):
        y2 = mp.log(hs) / sd + mus
        return p * (s * fd * hs ** (2 * mu + 2) * n(e * y2) - k * dd * hs ** (2 * mu)
                    * n(e * (y2 - sd)))

    def e_(e):
        x2, y2 = mp.log(s / h) / sd + mus, mp.log(hs) / sd + mus
        return rebate * dd * (n(e * (x2 - sd)) - hs ** (2 * mu) * n(e * (y2 - sd)))

    def f(e):
        lam = mp.sqrt(mu * mu + 2 * rd / vol**2)
        z = mp.log(hs) / sd + lam * sd
        return rebate * (hs ** (mu + lam) * n(e * z) + hs ** (mu - lam) * n(e * (z - 2 * lam * sd)))

    above = k >= h
    if is_call:
        return {"down_in": c(1, 1) + e_(1) if above else a(1) - b(1) + d(1, 1) + e_(1),
                "up_in": a(1) + e_(-1) if above else b(1) - c(-1, 1) + d(-1, 1) + e_(-1),
                "down_out": a(1) - c(1, 1) + f(1) if above else b(1) - d(1, 1) + f(1),
                "up_out": f(-1) if above else a(1) - b(1) + c(-1, 1) - d(-1, 1) + f(-1)}[bt]
    return {"down_in": b(-1) - c(1, -1) + d(1, -1) + e_(1) if above else a(-1) + e_(1),
            "up_in": a(-1) - b(-1) + d(-1, -1) + e_(-1) if above else c(-1, -1) + e_(-1),
            "down_out": a(-1) - b(-1) + c(1, -1) - d(1, -1) + f(1) if above else f(1),
            "up_out": b(-1) - d(-1, -1) + f(-1) if above else a(-1) - c(-1, -1) + f(-1)}[bt]


GRID = list(itertools.product(((0.043, 0.021), (-0.005, 0.035)), (0.04, 0.12), (30, 1826)))


@pytest.mark.parametrize("rates,vol,days", GRID)
def test_barrier_closed_forms_are_accurate(rates, vol, days):
    rd, rf = rates
    tau = days / 365.0
    dd, fd = float(mp.e ** (-rd * tau)), float(mp.e ** (-rf * tau))
    for bt, h, k, is_call, rebate in itertools.product(
        ("down_in", "down_out", "up_in", "up_out"), (0.80, 1.05, 1.12, 1.45), (0.95, 1.08, 1.30),
        (True, False), (0.0, 0.01),
    ):
        if (bt.startswith("up") and h <= SPOT) or (bt.startswith("down") and h >= SPOT):
            continue
        ours = barrier_price(SPOT, k, h, tau, dd, fd, vol, is_call=is_call, barrier_type=bt,
                             rebate=rebate)
        exact = float(_reference(SPOT, k, h, tau, rd, rf, vol, is_call, bt, rebate))
        assert ours == pytest.approx(exact, rel=1e-13, abs=5e-16)


@pytest.mark.parametrize("rates,vol,days", GRID)
def test_touch_closed_forms_are_accurate(rates, vol, days):
    rd, rf = rates
    tau = days / 365.0
    dd, fd = float(mp.e ** (-rd * tau)), float(mp.e ** (-rf * tau))
    s_, mu = vol * mp.sqrt(tau), (mp.mpf(rd) - rf) / vol**2 - mp.mpf(1) / 2
    for h in (0.80, 1.05, 1.12, 1.45):
        direction = "up" if h > SPOT else "down"
        eta = -1 if direction == "up" else 1
        lhs = mp.log(mp.mpf(h) / SPOT)
        exact = (mp.ncdf(eta * (lhs / s_ - mu * s_))
                 + (mp.mpf(h) / SPOT) ** (2 * mu) * mp.ncdf(eta * (lhs / s_ + mu * s_)))
        p = touch_probability(SPOT, h, tau, dd, fd, vol, direction=direction)
        # relative accuracy down to probabilities of 1e-152, where exp(-349) loses 1e-13
        assert p == pytest.approx(float(exact), rel=1e-12, abs=1e-300)
        lam = mp.sqrt(mu * mu + 2 * mp.mpf(rd) / vol**2)
        z = lhs / s_ + lam * s_
        hit = ((mp.mpf(h) / SPOT) ** (mu + lam) * mp.ncdf(eta * z)
               + (mp.mpf(h) / SPOT) ** (mu - lam) * mp.ncdf(eta * (z - 2 * lam * s_)))
        ours = one_touch_price(SPOT, h, tau, dd, fd, vol, direction=direction, pay_at_hit=True)
        assert ours == pytest.approx(float(hit), rel=1e-12, abs=1e-300)
