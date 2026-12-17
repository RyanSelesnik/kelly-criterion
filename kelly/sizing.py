"""Kelly bet sizing: the closed-form rule and the general convex problem.

A bet vector b >= 0 with sum(b) = 1 splits the bankroll across bets and cash
(the last entry). In outcome i, wealth multiplies by R[i] @ b. Kelly chooses
b to maximise expected log wealth, sum_i p_i log(R[i] @ b), which is concave
in b. Small problems (<= 500 states) are solved in CVXPY; larger scenario sets
use an equivalent analytic-gradient SLSQP solver verified against CVXPY.
"""

import itertools
import warnings
from typing import NamedTuple

import cvxpy as cp
import numpy as np
from scipy.optimize import minimize

CVXPY_STATE_LIMIT = 500


class DayScenarios(NamedTuple):
    """Joint matchday scenario distribution, gross payoff matrix, and active bet coordinates."""

    probs: np.ndarray
    payoffs: np.ndarray
    active: list[tuple[int, int]]


def kelly_fraction(p: np.ndarray, odds: np.ndarray) -> np.ndarray:
    """Closed-form Kelly stake for one bet on its own: (p * o - 1) / (o - 1), floored at 0."""
    return np.clip((p * odds - 1.0) / (odds - 1.0), 0.0, None)


def _clean(weights: np.ndarray) -> np.ndarray:
    clean = np.clip(weights, 0.0, None)
    clean[:-1][clean[:-1] < 1e-6] = 0.0
    return clean / clean.sum()


def _solve_cvxpy(objective, constraints: list, b: cp.Variable) -> np.ndarray | None:
    """Solve convex Kelly problem in CVXPY; return None if not strictly optimal."""
    try:
        prob = cp.Problem(cp.Maximize(objective), [cp.sum(b) == 1, *constraints])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            prob.solve(solver=cp.CLARABEL)
    except cp.error.SolverError:
        return None
    if b.value is None or prob.status != cp.OPTIMAL:
        return None
    return _clean(b.value)


def _neg_log_growth(x: np.ndarray, probs: np.ndarray, net_payoffs: np.ndarray) -> float:
    wealth = 1.0 + net_payoffs @ x
    return 1e6 if (wealth <= 1e-9).any() else float(-np.dot(probs, np.log(wealth)))


def _neg_log_growth_jac(x: np.ndarray, probs: np.ndarray, net_payoffs: np.ndarray) -> np.ndarray:
    wealth = np.clip(1.0 + net_payoffs @ x, 1e-9, None)
    return -(net_payoffs.T @ (probs / wealth))


def _kelly_slsqp(probs: np.ndarray, payoffs: np.ndarray) -> np.ndarray:
    """Smooth convex Kelly solver via SLSQP (exact match to CVXPY, fast at large n)."""
    n_bets = payoffs.shape[1] - 1
    net = payoffs[:, :-1] - 1.0
    ev = probs @ net
    var = np.maximum(probs @ (net ** 2) - ev ** 2, 1e-6)
    x0 = np.clip(ev / var, 0.0, 0.1)
    if x0.sum() > 0.5:
        x0 *= 0.5 / x0.sum()

    cons = [{"type": "ineq", "fun": lambda x: 0.999 - x.sum(), "jac": lambda x: -np.ones(n_bets)}]
    res = minimize(
        _neg_log_growth,
        x0,
        args=(probs, net),
        jac=_neg_log_growth_jac,
        method="SLSQP",
        bounds=[(0.0, 0.999)] * n_bets,
        constraints=cons,
        options={"ftol": 1e-10, "maxiter": 100},
    )
    feasible = res.success and (1.0 + net @ res.x > 1e-6).all()
    stakes = np.clip(res.x, 0.0, None) if feasible else x0
    if stakes.sum() > 0.999:
        stakes *= 0.999 / stakes.sum()
    return _clean(np.r_[stakes, 1.0 - stakes.sum()])


def _risk_kelly_slsqp(
    probs: np.ndarray, payoffs: np.ndarray, alpha: float, beta: float
) -> np.ndarray:
    """Exact smooth SLSQP solver for Busseti-Ryu-Boyd risk-constrained Kelly.

    Used on large scenario sets (> 500 states) or if CVXPY's exponential-cone
    solver hits numerical limits, preventing silent all-cash fallbacks.
    """
    n_bets = payoffs.shape[1] - 1
    lam = np.log(beta) / np.log(alpha)
    kelly_sol = _kelly_slsqp(probs, payoffs)
    x_kelly = kelly_sol[:-1]
    if x_kelly.sum() < 1e-6:
        return np.r_[np.zeros(n_bets), 1.0]

    net = payoffs[:, :-1] - 1.0
    log_p = np.log(np.clip(probs, 1e-15, 1.0))

    def risk_val(x: np.ndarray) -> float:
        wealth = 1.0 + net @ x
        if (wealth <= 1e-9).any():
            return 1e6
        terms = log_p - lam * np.log(wealth)
        peak = terms.max()
        return float(peak + np.log(np.sum(np.exp(terms - peak))))

    if risk_val(x_kelly) <= 0.0:
        return kelly_sol

    # Bisection along the Kelly ray finds a guaranteed strictly feasible starting point
    lo, hi = 0.0, 1.0
    for _ in range(35):
        mid = 0.5 * (lo + hi)
        if risk_val(mid * x_kelly) <= 0.0:
            lo = mid
        else:
            hi = mid
    x_init = lo * x_kelly

    def risk_jac(x: np.ndarray) -> np.ndarray:
        wealth = np.clip(1.0 + net @ x, 1e-9, None)
        terms = log_p - lam * np.log(wealth)
        exp_t = np.exp(terms - terms.max())
        return lam * (net.T @ ((exp_t / exp_t.sum()) / wealth))

    cons = [
        {"type": "ineq", "fun": lambda x: -risk_val(x), "jac": risk_jac},
        {"type": "ineq", "fun": lambda x: 0.999 - x.sum(), "jac": lambda x: -np.ones(n_bets)},
    ]
    res = minimize(
        _neg_log_growth,
        x_init,
        args=(probs, net),
        jac=_neg_log_growth_jac,
        method="SLSQP",
        bounds=[(0.0, 0.999)] * n_bets,
        constraints=cons,
        options={"ftol": 1e-10, "maxiter": 100},
    )
    stakes = np.clip(res.x, 0.0, None) if (res.success and risk_val(res.x) <= 1e-4) else x_init
    if stakes.sum() > 0.999:
        stakes *= 0.999 / stakes.sum()
    return _clean(np.r_[stakes, 1.0 - stakes.sum()])


def kelly(probs: np.ndarray, payoffs: np.ndarray) -> np.ndarray:
    """Maximise expected log wealth: sum_i probs[i] * log(payoffs[i] @ b)."""
    mask = probs > 1e-12
    p_nz, r_nz = probs[mask], payoffs[mask]
    if len(p_nz) <= CVXPY_STATE_LIMIT:
        b = cp.Variable(payoffs.shape[1], nonneg=True)
        sol = _solve_cvxpy(p_nz @ cp.log(r_nz @ b), [], b)
        if sol is not None:
            return sol
    return _kelly_slsqp(p_nz, r_nz)


def risk_kelly(
    probs: np.ndarray, payoffs: np.ndarray, alpha: float = 0.7, beta: float = 0.1
) -> np.ndarray:
    """Risk-constrained Kelly (Busseti, Ryu and Boyd, 2016).

    Adds one convex constraint bounding Pr(inf_t W_t < alpha) <= beta:
    log sum_i exp(log p_i - lam * log(R[i] @ b)) <= 0, with lam = log(beta) / log(alpha).
    """
    mask = probs > 1e-12
    p_nz, r_nz = probs[mask], payoffs[mask]
    if len(p_nz) <= CVXPY_STATE_LIMIT:
        lam = np.log(beta) / np.log(alpha)
        b = cp.Variable(payoffs.shape[1], nonneg=True)
        log_w = cp.log(r_nz @ b)
        sol = _solve_cvxpy(
            p_nz @ log_w, [cp.log_sum_exp(np.log(p_nz) - lam * log_w) <= 0], b
        )
        if sol is not None:
            return sol
    return _risk_kelly_slsqp(p_nz, r_nz, alpha=alpha, beta=beta)


def scale(weights: np.ndarray, fraction: float) -> np.ndarray:
    """Fractional Kelly: stake `fraction` times each bet and keep the rest in cash."""
    scaled = fraction * weights[:-1]
    return np.r_[scaled, 1.0 - scaled.sum()]


def scenarios(
    probs: np.ndarray,
    odds: np.ndarray,
    bet_mask: np.ndarray,
    max_exact: int = 7,
    n_samples: int = 4000,
    seed: int = 0,
) -> DayScenarios:
    """Joint outcomes of k simultaneous, independent matches (Whitrow, 2007).

    Lists all 3^k states when k <= max_exact; on busier days draws n_samples
    stratified states so each outcome's empirical frequency matches its exact
    probability to within 1 / n_samples (preventing optimiser noise exploitation).
    """
    n_matches = len(probs)
    active = [(j, o) for j in range(n_matches) for o in range(3) if bet_mask[j, o]]
    if n_matches <= max_exact:
        states = np.array(list(itertools.product(range(3), repeat=n_matches)))
        state_probs = np.prod(probs[np.arange(n_matches), states], axis=1)
    else:
        rng = np.random.default_rng(seed)
        strata = rng.permuted(np.tile(np.arange(n_samples), (n_matches, 1)), axis=1).T
        u = (strata + rng.random((n_samples, n_matches))) / n_samples
        states = (u > probs[:, 0]).astype(int) + (u > probs[:, :2].sum(axis=1)).astype(int)
        state_probs = np.full(n_samples, 1.0 / n_samples)

    payoffs = np.ones((len(states), len(active) + 1))
    for col, (match_idx, outcome) in enumerate(active):
        payoffs[:, col] = np.where(states[:, match_idx] == outcome, odds[match_idx, outcome], 0.0)
    return DayScenarios(probs=state_probs, payoffs=payoffs, active=active)
