"""Bet sizing as convex optimisation (CVXPY).

Every sizer takes outcome probabilities p (n,) and a payoff matrix R (n, m),
where the last column is cash. If outcome i happens, wealth multiplies by
R[i] @ b. Each returns b >= 0 with sum(b) = 1.

- kelly:        maximise expected log wealth.
- risk_kelly:   Busseti, Ryu, Boyd (2016), "Risk-Constrained Kelly Gambling".
                log sum_i exp(log p_i - lam * log(R_i b)) <= 0 bounds
                Prob(wealth ever falls below alpha) <= beta,
                with lam = log(beta) / log(alpha).
- robust_kelly: Sun and Boyd, "Distributional Robust Kelly Gambling".
                Maximise the worst case over p in a box [lo, hi] on the
                simplex, via the dual of the inner linear programme.
- max_sharpe:   maximise expected return over its standard deviation.
- fractional:   bet a fraction f of any sizer and keep the rest in cash.
"""

import cvxpy as cp
import numpy as np


def _cash(m: int) -> np.ndarray:
    return np.r_[np.zeros(m - 1), 1.0]


def _clean(b: np.ndarray | None, m: int) -> np.ndarray:
    if b is None:
        return _cash(m)
    b = np.clip(b, 0, None)
    b[:-1][b[:-1] < 1e-4] = 0  # drop numerical dust
    return b / b.sum()


def _solve(objective, constraints, b: cp.Variable) -> np.ndarray:
    cp.Problem(cp.Maximize(objective), [cp.sum(b) == 1, *constraints]).solve(
        solver=cp.CLARABEL)
    return _clean(b.value, b.shape[0])


def kelly(p: np.ndarray, R: np.ndarray) -> np.ndarray:
    b = cp.Variable(R.shape[1], nonneg=True)
    return _solve(p @ cp.log(R @ b), [], b)


def risk_kelly(p: np.ndarray, R: np.ndarray, alpha: float = 0.7,
               beta: float = 0.1) -> np.ndarray:
    lam = np.log(beta) / np.log(alpha)
    b = cp.Variable(R.shape[1], nonneg=True)
    log_w = cp.log(R @ b)
    return _solve(p @ log_w, [cp.log_sum_exp(np.log(p) - lam * log_w) <= 0], b)


def robust_kelly(p: np.ndarray, R: np.ndarray, lo: np.ndarray,
                 hi: np.ndarray) -> np.ndarray:
    n = len(p)
    b = cp.Variable(R.shape[1], nonneg=True)
    nu, y, z = cp.Variable(), cp.Variable(n, nonneg=True), cp.Variable(n, nonneg=True)
    return _solve(nu + lo @ y - hi @ z, [nu + y - z <= cp.log(R @ b)], b)


def max_sharpe(p: np.ndarray, R: np.ndarray) -> np.ndarray:
    rho = R[:, :-1] - 1
    mu = p @ rho
    if mu.max() <= 0:
        return _cash(R.shape[1])
    cov = (rho - mu).T @ np.diag(p) @ (rho - mu) + 1e-9 * np.eye(len(mu))
    y = cp.Variable(len(mu), nonneg=True)
    cp.Problem(cp.Minimize(cp.quad_form(y, cov)), [mu @ y == 1]).solve(solver=cp.CLARABEL)
    return np.r_[y.value / y.value.sum(), 0.0]


def fractional(sizer, f: float):
    """Bet f times what `sizer` bets, keeping the rest in cash."""
    def sized(p, R, **kw):
        b = sizer(p, R, **kw)
        return np.r_[f * b[:-1], 1 - f * b[:-1].sum()]
    return sized
