"""Score bets, evaluate calibration, and simulate simultaneous bankrolls."""

import numpy as np
import pandas as pd

from kelly.data import payoffs
from kelly.sizing import build_day_scenarios, joint_kelly, joint_risk_kelly, kl_robust_kelly


def bootstrap_ci(x: np.ndarray, n: int = 10_000, seed: int = 0) -> tuple[float, float]:
    """95% i.i.d. bootstrap interval for the mean of x."""
    if len(x) == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    batch = max(1, 2_000_000 // max(len(x), 1))  # keep memory to about 16 MB
    means = np.concatenate([rng.choice(x, size=(min(batch, n - i), len(x))).mean(axis=1)
                            for i in range(0, n, batch)])
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def clustered_bootstrap_ci(x: np.ndarray, groups: np.ndarray, n: int = 5_000,
                           seed: int = 0) -> tuple[float, float]:
    """95% matchday-clustered bootstrap interval (accounts for same-day correlation)."""
    if len(x) == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    uniq = pd.unique(groups)
    sums = np.array([x[groups == g].sum() for g in uniq])
    cnts = np.array([(groups == g).sum() for g in uniq])
    k = len(uniq)
    idx = rng.integers(0, k, size=(n, k))
    means = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def log_loss(p: np.ndarray, result: np.ndarray) -> float:
    return float(-np.log(np.clip(p[np.arange(len(result)), result], 1e-12, 1.0)).mean())


def brier_score(p: np.ndarray, result: np.ndarray) -> float:
    oh = np.eye(3)[result]
    return float(np.mean(np.sum((p - oh) ** 2, axis=1)))


def rps(p: np.ndarray, result: np.ndarray) -> float:
    """Ranked probability score for ordered football outcomes (H, D, A)."""
    oh = np.eye(3)[result]
    return float(np.mean(np.mean((np.cumsum(p, axis=1)[:, :2] - np.cumsum(oh, axis=1)[:, :2]) ** 2, axis=1)))


def classwise_ece(p: np.ndarray, result: np.ndarray, bins: int = 15) -> float:
    """Three-outcome classwise ECE (Walsh and Joshi, 2024)."""
    oh = np.eye(3)[result]
    ece = 0.0
    for c in range(3):
        pc, yc = p[:, c], oh[:, c]
        edges = np.quantile(pc, np.linspace(0, 1, bins + 1))
        idx = np.clip(np.searchsorted(edges, pc, side="right") - 1, 0, bins - 1)
        for b in range(bins):
            m = idx == b
            if m.any():
                ece += m.mean() * abs(yc[m].mean() - pc[m].mean())
    return float(ece / 3.0)


def yushkov_test(p_close: np.ndarray, predictors: dict[str, np.ndarray]) -> dict:
    """Price-controlled regression in logit space (Yushkov, 2026).

    Regresses logit(p_close) jointly on all predictors to separate genuine
    incremental information from miscalibration.
    """
    def logit(p):
        p = np.clip(p, 1e-6, 1.0 - 1e-6)
        return np.log(p / (1.0 - p))

    y = logit(p_close).ravel()
    names = list(predictors.keys())
    X = np.column_stack([np.ones(len(y))] + [logit(predictors[k]).ravel() for k in names])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    r2_full = float(1.0 - np.var(y - X @ beta) / np.var(y))
    # R2 without last predictor to report incremental variance explained
    beta_sub = np.linalg.lstsq(X[:, :-1], y, rcond=None)[0]
    r2_sub = float(1.0 - np.var(y - X[:, :-1] @ beta_sub) / np.var(y))
    return {
        "intercept": float(beta[0]),
        "coefs": {k: float(v) for k, v in zip(names, beta[1:])},
        "r2_full": r2_full,
        "r2_without_last": r2_sub,
    }


def value_bets(m: dict, min_ev: float = 0.0, p_key: str = "p",
               close_key: str = "p_close") -> dict:
    """Every outcome with expected value above min_ev, scored at flat stakes."""
    p = m[p_key]
    p_close = m[close_key]
    rows, cols = np.nonzero(p * m["odds"] > 1.0 + min_ev)
    odds = m["odds"][rows, cols]
    out = {
        "returns": np.where(m["result"][rows] == cols, odds - 1.0, -1.0),
        "clv": p_close[rows, cols] * odds - 1.0,
        "ev": p[rows, cols] * odds - 1.0,
        "odds": odds,
        "dates": m["date"][rows],
    }
    if "p_close_shin" in m:
        out["clv_shin"] = m["p_close_shin"][rows, cols] * odds - 1.0
    if "p_close_prop" in m:
        out["clv_prop"] = m["p_close_prop"][rows, cols] * odds - 1.0
    return out


def fit_winners_curse(p_oof: np.ndarray, p_close: np.ndarray,
                      odds: np.ndarray) -> tuple[float, float]:
    """Fit Empirical-Bayes Winner's Curse shrinkage E[CLV | EV > 0] = a + b * EV
    strictly on in-sample out-of-fold predictions (Smith & Winkler 2006; Baker & McHale 2013).
    """
    ev = p_oof * odds - 1.0
    clv = p_close * odds - 1.0
    r, c = np.nonzero(ev > 0.0)
    A = np.column_stack([np.ones(len(r)), ev[r, c]])
    a, b = np.linalg.lstsq(A, clv[r, c], rcond=None)[0]
    return float(a), float(b)


def shrink_winners_curse(p: np.ndarray, odds: np.ndarray, a: float, b: float) -> np.ndarray:
    """Apply Winner's Curse edge shrinkage to positive-EV outcomes and renormalise."""
    out = p.copy()
    for i in range(len(p)):
        ev_i = p[i] * odds[i] - 1.0
        pos = ev_i > 0.0
        if pos.any():
            new_ev = a + b * ev_i[pos]
            p_new = np.clip((1.0 + new_ev) / odds[i, pos], 1e-4, 0.99)
            delta = p_new.sum() - p[i, pos].sum()
            out[i, pos] = p_new
            if (~pos).any():
                rest = p[i, ~pos]
                out[i, ~pos] = np.clip(rest - delta * (rest / rest.sum()), 1e-4, 0.99)
            out[i] /= out[i].sum()
    return out


def summarise(path: np.ndarray, bets: int, factors: np.ndarray | None = None) -> dict:
    out = {
        "path": path,
        "bets": bets,
        "final": float(path[-1]),
        "growth": float(np.log(max(path[-1], 1e-12)) / max(len(path) - 1, 1)),
        "drawdown": float(1.0 - (path / np.maximum.accumulate(path)).min()),
    }
    if factors is not None:
        out["factors"] = factors
    return out


def simulate(m: dict, sizer, min_ev: float = 0.0) -> dict:
    """Bet match by match with sizer(p, R) and track the bankroll."""
    wealth, path, bets = 1.0, [1.0], 0
    for p, odds, r in zip(m["p"], m["odds"], m["result"]):
        ok = p * odds > 1.0 + min_ev
        if ok.any():
            R = payoffs(np.where(ok, odds, 0.0))
            b = sizer(p, R)
            if b[:-1].sum() > 0:
                bets += 1
                wealth *= R[r] @ b
        path.append(wealth)
    return summarise(np.array(path), bets)


def make_day_sizer(kind: str, **kw):
    """Build a simultaneous matchday portfolio sizer for simulate_simultaneous."""
    if kind == "kelly":
        f = kw.get("f", 1.0)
        def fn(pk, ok, mk, seed):
            ps, Rs, act = build_day_scenarios(pk, ok, mk, seed=seed)
            return joint_kelly(ps, Rs, f=f), act
        return fn
    if kind == "risk_kelly":
        alpha, beta = kw.get("alpha", 0.7), kw.get("beta", 0.1)
        def fn(pk, ok, mk, seed):
            ps, Rs, act = build_day_scenarios(pk, ok, mk, max_exact=5, n_saa=512, seed=seed)
            return joint_risk_kelly(ps, Rs, alpha=alpha, beta=beta), act
        return fn
    if kind == "kl_robust":
        delta = kw.get("delta", 0.0003)
        def fn(pk, ok, mk, seed):
            if len(pk) <= 4:
                ps, Rs, act = build_day_scenarios(pk, ok, mk, max_exact=4, seed=seed)
                return kl_robust_kelly(ps, Rs, delta=delta * len(pk)), act
            act = [(j, o) for j in range(len(pk)) for o in range(3) if mk[j, o]]
            b = np.zeros(len(act) + 1)
            cmap = {a: c for c, a in enumerate(act)}
            for j in range(len(pk)):
                Rm = payoffs(np.where(mk[j], ok[j], 0.0))
                bm = kl_robust_kelly(pk[j], Rm, delta=delta)
                for o in range(3):
                    if mk[j, o]:
                        b[cmap[(j, o)]] = bm[o]
            if b[:-1].sum() > 0.5:
                b[:-1] *= 0.5 / b[:-1].sum()
            b[-1] = 1.0 - b[:-1].sum()
            return b, act
        return fn
    raise ValueError(f"Unknown day sizer: {kind}")


def simulate_simultaneous(m: dict, day_sizer, min_ev: float = 0.0,
                          p_size: np.ndarray | None = None) -> dict:
    """Realistic matchday-grouped simultaneous bankroll simulation.

    All eligible matches on the same date are sized jointly under a single
    bankroll budget (no intraday reuse of unsettled capital). Optionally selects
    bets using m['p'] > (1 + min_ev)/odds and sizes them using p_size (e.g.
    Winner's-Curse-shrunk probabilities).
    """
    p_sel = m["p"]
    p_use = p_sel if p_size is None else p_size
    odds, results, dates = m["odds"], m["result"], m["date"]
    wealth, path, factors, bets = 1.0, [1.0], [], 0

    for dt in pd.unique(dates):
        idx = np.flatnonzero(dates == dt)
        ok_d = (p_sel[idx] * odds[idx]) > (1.0 + min_ev)
        if not ok_d.any():
            path.append(wealth)
            continue
        has_b = ok_d.any(axis=1)
        pk = p_use[idx][has_b]
        ok = odds[idx][has_b]
        rk = results[idx][has_b]
        mk = ok_d[has_b] & (pk * ok > 1.0)
        if not mk.any():
            path.append(wealth)
            continue
        seed = int(pd.Timestamp(dt).value % 100_000)
        b, active = day_sizer(pk, ok, mk, seed)
        mult = float(b[-1])
        for col, (j, o) in enumerate(active):
            if b[col] > 0.0:
                bets += 1
                if rk[j] == o:
                    mult += float(b[col] * ok[j, o])
        wealth *= mult
        factors.append(mult)
        path.append(wealth)
    return summarise(np.array(path), bets, factors=np.array(factors))


def resample(factors: np.ndarray, runs: int = 1000, keep: float = 0.9,
             seed: int = 0) -> dict:
    """Final bankrolls over runs that shuffle the days and drop 1 - keep of them."""
    if len(factors) == 0:
        return {"median": 1.0, "mean": 1.0, "q05": 1.0, "q95": 1.0, "ruin": 0.0}
    rng = np.random.default_rng(seed)
    n = int(round(keep * len(factors)))
    finals, mins = np.empty(runs), np.empty(runs)
    for i in range(runs):
        path = np.cumprod(np.r_[1.0, rng.permutation(factors)[:n]])
        finals[i], mins[i] = path[-1], path.min()
    return {"median": float(np.median(finals)), "mean": float(finals.mean()),
            "q05": float(np.percentile(finals, 5)), "q95": float(np.percentile(finals, 95)),
            "ruin": float(np.mean(mins < 1e-4))}
