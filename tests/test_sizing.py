import numpy as np

from kelly.data import devig_power
from kelly.sizing import (
    _kelly_slsqp,
    _risk_kelly_slsqp,
    kelly,
    kelly_fraction,
    risk_kelly,
    scenarios,
)


def test_convex_kelly_matches_closed_form_for_one_bet():
    p, odds = 0.55, 2.0
    payoffs = np.array([[odds, 1.0], [0.0, 1.0]])  # win, lose; columns: bet, cash
    b = kelly(np.array([p, 1 - p]), payoffs)
    assert abs(b[0] - kelly_fraction(np.array(p), np.array(odds))) < 1e-4


def test_no_edge_means_no_bet():
    payoffs = np.array([[2.0, 1.0], [0.0, 1.0]])
    assert kelly(np.array([0.5, 0.5]), payoffs)[0] < 1e-4
    assert kelly_fraction(np.array(0.45), np.array(2.0)) == 0.0


def test_risk_constraint_bets_less_than_kelly():
    payoffs = np.array([[2.0, 1.0], [0.0, 1.0]])
    p = np.array([0.6, 0.4])
    assert risk_kelly(p, payoffs)[0] < kelly(p, payoffs)[0]


def test_power_devig_gives_probabilities_and_shrinks_longshots_more():
    odds = np.array([[1.5, 4.0, 7.0]])
    p = devig_power(odds)
    assert abs(p.sum() - 1) < 1e-9
    implied = 1 / odds[0]
    assert p[0, 2] / implied[2] < p[0, 0] / implied[0]


def test_sampled_scenarios_match_marginals():
    rng = np.random.default_rng(0)
    p = rng.dirichlet([5, 3, 3], size=12)
    odds = 1 / p
    bet_mask = np.ones_like(p, dtype=bool)
    day = scenarios(p, odds, bet_mask)
    for col, (match_idx, outcome) in enumerate(day.active):
        assert abs(day.probs @ (day.payoffs[:, col] > 0) - p[match_idx, outcome]) < 1e-3


def test_slsqp_matches_cvxpy_for_kelly_and_risk_kelly():
    p = np.array([[0.52, 0.28, 0.20], [0.40, 0.30, 0.30], [0.60, 0.25, 0.15]])
    odds = np.array([[2.05, 3.40, 4.80], [2.40, 3.55, 3.20], [1.72, 3.80, 6.20]])
    day = scenarios(p, odds, p * odds > 1.0)  # 3^3 = 27 states -> CVXPY path
    assert np.allclose(
        kelly(day.probs, day.payoffs), _kelly_slsqp(day.probs, day.payoffs), atol=1e-4
    )
    assert np.allclose(
        risk_kelly(day.probs, day.payoffs),
        _risk_kelly_slsqp(day.probs, day.payoffs, 0.7, 0.1),
        atol=1e-4,
    )


def test_risk_kelly_stays_feasible_and_nonzero_on_busy_day():
    rng = np.random.default_rng(7)
    p = rng.dirichlet([4, 3, 3], size=40)
    odds = (1 / p) * 0.96
    odds[:, 0] = (1 / p[:, 0]) * 1.04
    day = scenarios(p, odds, p * odds > 1.0, seed=7)
    b = risk_kelly(day.probs, day.payoffs, alpha=0.7, beta=0.1)
    assert b[:-1].sum() > 0.05  # never silently drops to 100% cash
    lam = np.log(0.1) / np.log(0.7)
    terms = np.log(day.probs) - lam * np.log(day.payoffs @ b)
    risk = terms.max() + np.log(np.sum(np.exp(terms - terms.max())))
    assert risk <= 1e-4
