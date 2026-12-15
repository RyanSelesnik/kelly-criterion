"""Kelly variants from Boyd's group, for one match with mutually exclusive
outcomes (home, draw, away) plus cash.

- kelly:        maximise expected log wealth.
- risk_kelly:   Busseti, Ryu, Boyd (2016), "Risk-Constrained Kelly Gambling".
                Adds log sum_i exp(log p_i - lam * log(r_i^T b)) <= 0, which
                bounds Prob(wealth ever falls below alpha) <= beta with
                lam = log(beta) / log(alpha).
- robust_kelly: distributionally robust Kelly (Sun and Boyd). Maximises the
                worst-case expected log wealth over probabilities within
                +/- eps of the estimate (box set on the simplex), using the
                dual of the inner linear programme.

b = (bet on home, bet on draw, bet on away, cash), b >= 0, sum(b) = 1.
If outcome i happens, wealth multiplies by r_i^T b = odds_i * b_i + b_cash.
"""

import cvxpy as cp
import numpy as np

N = 3
_b = cp.Variable(N + 1, nonneg=True)
_odds = cp.Parameter(N, nonneg=True)
_p = cp.Parameter(N, nonneg=True)
_logp = cp.Parameter(N)
_wealth = cp.multiply(_odds, _b[:N]) + _b[N]  # r_i^T b for each outcome
_log_w = cp.log(_wealth)
_budget = [cp.sum(_b) == 1]

_kelly = cp.Problem(cp.Maximize(_p @ _log_w), _budget)

_lam = cp.Parameter(nonneg=True)
_risk = cp.Problem(
    cp.Maximize(_p @ _log_w),
    _budget + [cp.log_sum_exp(_logp - _lam * _log_w) <= 0],
)

_lo = cp.Parameter(N, nonneg=True)
_hi = cp.Parameter(N, nonneg=True)
_nu = cp.Variable()
_y = cp.Variable(N, nonneg=True)
_z = cp.Variable(N, nonneg=True)
_robust = cp.Problem(
    cp.Maximize(_nu + _lo @ _y - _hi @ _z),
    _budget + [_nu + _y - _z <= _log_w],
)


def _solve(problem: cp.Problem) -> np.ndarray:
    problem.solve(solver=cp.CLARABEL)
    if _b.value is None:
        return np.r_[np.zeros(N), 1.0]
    b = np.clip(_b.value, 0, None)
    b[:N][b[:N] < 1e-4] = 0  # drop numerical dust
    return b / b.sum()


def kelly(p: np.ndarray, odds: np.ndarray) -> np.ndarray:
    _p.value, _odds.value = p, odds
    return _solve(_kelly)


def risk_kelly(p: np.ndarray, odds: np.ndarray, alpha: float = 0.7,
               beta: float = 0.1) -> np.ndarray:
    _p.value, _odds.value, _logp.value = p, odds, np.log(p)
    _lam.value = np.log(beta) / np.log(alpha)
    return _solve(_risk)


def robust_kelly(p: np.ndarray, odds: np.ndarray, eps: float = 0.03) -> np.ndarray:
    _odds.value = odds
    _lo.value = np.clip(p - eps, 0, 1)
    _hi.value = np.clip(p + eps, 0, 1)
    return _solve(_robust)
