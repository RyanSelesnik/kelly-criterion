"""Bet sizing as convex optimisation (CVXPY + fast SAA for simultaneous events).

Every single-event / joint-state sizer takes outcome probabilities p (n,) and a
payoff matrix R (n, m), where the last column is cash. If outcome i happens,
wealth multiplies by R[i] @ b. Each returns b >= 0 with sum(b) = 1.

- kelly:                    maximise expected log wealth.
- risk_kelly:               Busseti, Ryu, Boyd (2016), "Risk-Constrained Kelly
                            Gambling": log sum_i exp(log p_i - lam * log(R_i b)) <= 0
                            bounds Prob(wealth ever falls below alpha) <= beta,
                            with lam = log(beta) / log(alpha).
- robust_kelly:             Sun and Boyd (2018), box ambiguity set via LP dual.
- kl_robust_kelly:          Sun and Boyd (2018), KL-divergence ambiguity set
                            {q in Delta : D_KL(q || p) <= delta} via exact
                            exponential-cone dual.
- ellipsoidal_robust_kelly: Sun and Boyd (2018, Theorem 3), L2-ball ambiguity
                            set {q in Delta : ||q - p||_2 <= rho} via SOCP dual.
- max_sharpe:               maximise expected return over standard deviation.
- fractional:               bet a fraction f of any sizer and keep rest in cash.
- build_day_scenarios / joint_kelly / joint_risk_kelly:
                            Whitrow (2007) simultaneous matchday portfolios:
                            exact 3^k enumeration for k <= 6 and antithetic
                            stratified Monte Carlo SAA for k > 6.
"""

import itertools

import cvxpy as cp
import numpy as np
from scipy.optimize import minimize


def _cash(m: int) -> np.ndarray:
    return np.r_[np.zeros(m - 1), 1.0]


def _clean(b: np.ndarray | None, m: int) -> np.ndarray:
    if b is None:
        return _cash(m)
    b = np.clip(b, 0.0, None)
    b[:-1][b[:-1] < 1e-5] = 0.0  # drop numerical dust
    s = b.sum()
    return b / s if s > 0 else _cash(m)


def _solve(objective, constraints, b: cp.Variable) -> np.ndarray:
    try:
        cp.Problem(cp.Maximize(objective), [cp.sum(b) == 1, *constraints]).solve(
            solver=cp.CLARABEL)
    except cp.error.SolverError:
        return _cash(b.shape[0])
    return _clean(b.value, b.shape[0])


def kelly(p: np.ndarray, R: np.ndarray) -> np.ndarray:
    mask = p > 1e-12
    b = cp.Variable(R.shape[1], nonneg=True)
    return _solve(p[mask] @ cp.log(R[mask] @ b), [], b)


def risk_kelly(p: np.ndarray, R: np.ndarray, alpha: float = 0.7,
               beta: float = 0.1) -> np.ndarray:
    mask = p > 1e-12
    pm, Rm = p[mask], R[mask]
    lam = np.log(beta) / np.log(alpha)
    b = cp.Variable(R.shape[1], nonneg=True)
    log_w = cp.log(Rm @ b)
    return _solve(pm @ log_w, [cp.log_sum_exp(np.log(pm) - lam * log_w) <= 0], b)


def robust_kelly(p: np.ndarray, R: np.ndarray, lo: np.ndarray,
                 hi: np.ndarray) -> np.ndarray:
    n = len(p)
    b = cp.Variable(R.shape[1], nonneg=True)
    nu, y, z = cp.Variable(), cp.Variable(n, nonneg=True), cp.Variable(n, nonneg=True)
    return _solve(nu + lo @ y - hi @ z, [nu + y - z <= cp.log(R @ b)], b)


def kl_robust_kelly(p: np.ndarray, R: np.ndarray, delta: float) -> np.ndarray:
    """Distributionally robust Kelly with KL-divergence ball D_KL(q || p) <= delta."""
    mask = p > 1e-12
    pm, Rm = p[mask], R[mask]
    nm, m = len(pm), R.shape[1]
    b = cp.Variable(m, nonneg=True)
    u = cp.Variable(nm)
    t = cp.Variable()
    tau = cp.Variable(nonneg=True)
    s = cp.Variable(nm, nonneg=True)
    constraints = [
        u >= -cp.log(Rm @ b),
        cp.constraints.ExpCone(u - t, cp.hstack([tau] * nm), cp.multiply(1.0 / pm, s)),
        cp.sum(s) <= tau,
    ]
    return _solve(-delta * tau - t, constraints, b)


def ellipsoidal_robust_kelly(p: np.ndarray, R: np.ndarray, rho: float) -> np.ndarray:
    """Distributionally robust Kelly with L2 ball ||q - p||_2 <= rho (Sun & Boyd, Thm 3)."""
    n, m = R.shape
    b = cp.Variable(m, nonneg=True)
    v = cp.Variable(n)
    nu = cp.Variable()
    y = cp.Variable(n, nonneg=True)
    d = v - nu - y
    return _solve(nu + p @ d - rho * cp.norm2(d), [v <= cp.log(R @ b)], b)


def max_sharpe(p: np.ndarray, R: np.ndarray) -> np.ndarray:
    rho = R[:, :-1] - 1.0
    mu = p @ rho
    if mu.max() <= 0:
        return _cash(R.shape[1])
    cov = (rho - mu).T @ np.diag(p) @ (rho - mu) + 1e-9 * np.eye(len(mu))
    y = cp.Variable(len(mu), nonneg=True)
    try:
        cp.Problem(cp.Minimize(cp.quad_form(y, cov)), [mu @ y == 1]).solve(solver=cp.CLARABEL)
    except cp.error.SolverError:
        return _cash(R.shape[1])
    if y.value is None or y.value.sum() <= 0:
        return _cash(R.shape[1])
    return np.r_[np.clip(y.value, 0.0, None) / np.clip(y.value, 0.0, None).sum(), 0.0]


def fractional(sizer, f: float):
    """Bet f times what `sizer` bets, keeping the rest in cash."""
    def sized(p, R, **kw):
        b = sizer(p, R, **kw)
        return np.r_[f * b[:-1], 1.0 - f * b[:-1].sum()]
    return sized


def build_day_scenarios(probs_k: np.ndarray, odds_k: np.ndarray, ok_k: np.ndarray,
                        max_exact: int = 6, n_saa: int = 2048,
                        seed: int = 42) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]]]:
    """Build joint (p_s, R_s, active_bets) for k simultaneous matches (Whitrow, 2007).

    Uses exact 3^k enumeration when k <= max_exact, and antithetic stratified
    Monte Carlo Sample Average Approximation (SAA) when k > max_exact.
    """
    k = len(probs_k)
    active = [(j, o) for j in range(k) for o in range(3) if ok_k[j, o]]
    M = len(active)
    if M == 0:
        return np.array([1.0]), np.ones((1, 1)), []

    if k <= max_exact:
        states = np.array(list(itertools.product(range(3), repeat=k)))
        p_s = np.prod(probs_k[np.arange(k), states], axis=1)
    else:
        rng = np.random.default_rng(seed)
        half = n_saa // 2
        u_base = (np.arange(half)[:, None] + rng.random((half, k))) / half
        for j in range(k):
            rng.shuffle(u_base[:, j])
        u = np.vstack([u_base, 1.0 - u_base])
        cdf = np.cumsum(probs_k, axis=1)
        states = (u > cdf[:, 0][None, :]).astype(int) + (u > cdf[:, 1][None, :]).astype(int)
        p_s = np.full(len(states), 1.0 / len(states))

    R = np.zeros((len(states), M + 1))
    for col, (j, o) in enumerate(active):
        R[states[:, j] == o, col] = odds_k[j, o]
    R[:, -1] = 1.0
    return p_s, R, active


def joint_kelly(p_s: np.ndarray, R: np.ndarray, f: float = 1.0) -> np.ndarray:
    """Fast exact convex joint Kelly over simultaneous scenarios (L-BFGS-B)."""
    M = R.shape[1] - 1
    if M == 0:
        return np.array([1.0])
    net = R[:, :-1] - 1.0

    def obj_grad(x):
        s = x.sum()
        if s >= 0.999:
            return 1e6 + 1e6 * (s - 0.999), np.full(M, 1e6)
        w = 1.0 + net @ x
        if (w <= 1e-9).any():
            return 1e6, np.zeros(M)
        return float(-np.dot(p_s, np.log(w))), -(net.T @ (p_s / w))

    x0 = np.full(M, min(0.01, 0.5 / M))
    res = minimize(obj_grad, x0, jac=True, method="L-BFGS-B",
                   bounds=[(0.0, 0.99)] * M, options={"ftol": 1e-12})
    x = np.clip(res.x, 0.0, None)
    if x.sum() > 0.999:
        x *= 0.999 / x.sum()
    x *= f
    x[x < 1e-5] = 0.0
    return np.r_[x, 1.0 - x.sum()]


def joint_risk_kelly(p_s: np.ndarray, R: np.ndarray, alpha: float = 0.7,
                     beta: float = 0.1) -> np.ndarray:
    """Busseti-Ryu-Boyd risk-constrained Kelly on simultaneous matchday scenarios.

    Uses CVXPY CLARABEL for small state spaces (<= 300 states) and exact smooth
    SLSQP initialized from the feasible ray along the joint Kelly direction for
    larger SAA scenario sets.
    """
    M = R.shape[1] - 1
    if M == 0:
        return np.array([1.0])
    mask = p_s > 1e-12
    pm, Rm = p_s[mask], R[mask]
    if len(pm) <= 300:
        try:
            lam = np.log(beta) / np.log(alpha)
            b = cp.Variable(R.shape[1], nonneg=True)
            log_w = cp.log(Rm @ b)
            prob = cp.Problem(cp.Maximize(pm @ log_w),
                              [cp.sum(b) == 1, cp.log_sum_exp(np.log(pm) - lam * log_w) <= 0])
            prob.solve(solver=cp.CLARABEL)
            if b.value is not None and prob.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
                return _clean(b.value, R.shape[1])
        except cp.error.SolverError:
            pass

    lam = np.log(beta) / np.log(alpha)
    b_k = joint_kelly(pm, Rm, f=1.0)
    x_k = b_k[:-1]
    if x_k.sum() < 1e-6:
        return _cash(R.shape[1])
    net = Rm[:, :-1] - 1.0
    log_p = np.log(pm)

    def risk_val(x):
        w = 1.0 + net @ x
        if (w <= 1e-9).any():
            return 1e6
        a = log_p - lam * np.log(w)
        am = a.max()
        return float(am + np.log(np.sum(np.exp(a - am))))

    if risk_val(x_k) <= 0.0:
        return b_k
    lo, hi = 0.0, 1.0
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        if risk_val(mid * x_k) <= 0.0:
            lo = mid
        else:
            hi = mid
    x_init = lo * x_k

    def obj(x):
        w = 1.0 + net @ x
        return 1e6 if (w <= 1e-9).any() else float(-np.dot(pm, np.log(w)))

    def obj_jac(x):
        w = np.clip(1.0 + net @ x, 1e-9, None)
        return -(net.T @ (pm / w))

    def con_jac(x):
        w = np.clip(1.0 + net @ x, 1e-9, None)
        a = log_p - lam * np.log(w)
        a -= a.max()
        ea = np.exp(a)
        return lam * (net.T @ ((ea / ea.sum()) / w))

    cons = [
        {"type": "ineq", "fun": lambda x: -risk_val(x), "jac": con_jac},
        {"type": "ineq", "fun": lambda x: 0.999 - x.sum(), "jac": lambda x: -np.ones(M)},
    ]
    res = minimize(obj, x_init, jac=obj_jac, method="SLSQP",
                   bounds=[(0.0, 0.99)] * M, constraints=cons,
                   options={"ftol": 1e-10, "maxiter": 100})
    x = np.clip(res.x, 0.0, None) if (res.success and risk_val(res.x) <= 1e-4) else x_init
    x[x < 1e-5] = 0.0
    if x.sum() > 0.999:
        x *= 0.999 / x.sum()
    return np.r_[x, 1.0 - x.sum()]
