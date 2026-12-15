"""Our own match probabilities, independent of the bookmaker.

Goals model: home goals ~ Poisson(exp(mu + home + attack_h - defence_a)) and
away goals ~ Poisson(exp(mu + attack_a - defence_h)), the independent Poisson
core of Dixon and Coles (1997). It is fitted per league by weighted maximum
likelihood on past matches only, with weights halving every `half_life` days
and a small ridge penalty so team strengths are identified. It is refitted
once a week, so every prediction uses only matches played before it.

Blend: log-linear pooling of the model with the market,
    p  proportional to  p_market^w_market * p_model^w_model,
with the two weights fitted by maximum likelihood in sample. A model weight
above zero means the model adds information the market lacks.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson

MAX_GOALS = 10
MIN_MATCHES = 8   # per team in the fit window before we trust its rating


def _fit(home, away, hg, ag, w, n_teams, ridge=1.0):
    """Weighted Poisson likelihood with analytic gradient."""
    def loss(x):
        mu, h, att, dfn = x[0], x[1], x[2:2 + n_teams], x[2 + n_teams:]
        lh = mu + h + att[home] - dfn[away]
        la = mu + att[away] - dfn[home]
        eh, ea = np.exp(lh), np.exp(la)
        f = np.sum(w * (eh - hg * lh + ea - ag * la)) + ridge * (att @ att + dfn @ dfn)
        rh, ra = w * (eh - hg), w * (ea - ag)
        g = np.zeros_like(x)
        g[0] = rh.sum() + ra.sum()
        g[1] = rh.sum()
        g[2:2 + n_teams] = (np.bincount(home, rh, n_teams) + np.bincount(away, ra, n_teams)
                            + 2 * ridge * att)
        g[2 + n_teams:] = (-np.bincount(away, rh, n_teams) - np.bincount(home, ra, n_teams)
                           + 2 * ridge * dfn)
        return f, g
    x0 = np.zeros(2 + 2 * n_teams)
    return minimize(loss, x0, jac=True, method="L-BFGS-B").x


def outcome_probs(lam_h: float, lam_a: float) -> np.ndarray:
    """P(home win, draw, away win) from two independent Poisson means."""
    k = np.arange(MAX_GOALS + 1)
    grid = np.outer(poisson.pmf(k, lam_h), poisson.pmf(k, lam_a))
    p = np.array([np.tril(grid, -1).sum(), np.trace(grid), np.triu(grid, 1).sum()])
    return p / p.sum()


def predict_league(df: pd.DataFrame, half_life: float = 365.0,
                   window: float = 730.0) -> np.ndarray:
    """Walk forward through one league; NaN rows where a team lacks history."""
    xi = np.log(2) / half_life
    out = np.full((len(df), 3), np.nan)
    week = df["Date"].dt.to_period("W")
    for wk in week.unique():
        now = df.loc[week == wk, "Date"].min()
        past = df[(df["Date"] < now) & (df["Date"] >= now - pd.Timedelta(days=window))]
        if len(past) < 100:
            continue
        teams = pd.Index(pd.unique(past[["HomeTeam", "AwayTeam"]].to_numpy().ravel()))
        counts = pd.concat([past["HomeTeam"], past["AwayTeam"]]).value_counts()
        h, a = teams.get_indexer(past["HomeTeam"]), teams.get_indexer(past["AwayTeam"])
        age = (now - past["Date"]).dt.days.to_numpy()
        x = _fit(h, a, past["FTHG"].to_numpy(), past["FTAG"].to_numpy(),
                 np.exp(-xi * age), len(teams))
        mu, home, att, dfn = x[0], x[1], x[2:2 + len(teams)], x[2 + len(teams):]
        for i in np.flatnonzero(week == wk):
            ht, at = df["HomeTeam"].iat[i], df["AwayTeam"].iat[i]
            if counts.get(ht, 0) < MIN_MATCHES or counts.get(at, 0) < MIN_MATCHES:
                continue
            hi, ai = teams.get_loc(ht), teams.get_loc(at)
            out[i] = outcome_probs(np.exp(mu + home + att[hi] - dfn[ai]),
                                   np.exp(mu + att[ai] - dfn[hi]))
    return out


def pool(p_market: np.ndarray, p_model: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Log-linear pool; falls back to the market where the model has no view."""
    p_model = np.where(np.isnan(p_model), p_market, p_model)
    z = w[0] * np.log(p_market) + w[1] * np.log(p_model)
    z = np.exp(z - z.max(axis=1, keepdims=True))
    return z / z.sum(axis=1, keepdims=True)


def fit_pool(p_market: np.ndarray, p_model: np.ndarray, result: np.ndarray) -> np.ndarray:
    """Pooling weights that maximise the log-likelihood of the results."""
    ok = ~np.isnan(p_model).any(axis=1)
    def nll(w):
        p = pool(p_market[ok], p_model[ok], w)
        return -np.log(p[np.arange(ok.sum()), result[ok]]).mean()
    return minimize(nll, x0=np.array([1.0, 0.0]), method="Nelder-Mead").x


def _softmax(z: np.ndarray) -> np.ndarray:
    z = np.exp(z - z.max(axis=1, keepdims=True))
    return z / z.sum(axis=1, keepdims=True)


def decorrelated(p_model: np.ndarray, p_market: np.ndarray, result: np.ndarray,
                 gamma: float) -> np.ndarray:
    """Recalibrate the goals model with the decorrelation loss of Hubacek,
    Sourek and Zelezny (2020), "Beating the market with a bad predictive model":

        mean over matches and outcomes of (t - r)^2 - gamma * (t - m)^2,

    where t is our probability, r the one-hot result, and m the market.
    gamma = 0 is plain calibration (Brier score). Returns weights (a, b) for
    t = softmax(a_k + b_k * log p_model_k).
    """
    y = np.eye(3)[result]
    logp = np.log(p_model)
    def loss(w):
        t = _softmax(w[:3] + w[3:] * logp)
        return np.mean(np.sum((t - y) ** 2 - gamma * (t - p_market) ** 2, axis=1))
    return minimize(loss, x0=np.r_[np.zeros(3), np.ones(3)], method="L-BFGS-B").x


def apply_decorrelated(p_model: np.ndarray, w: np.ndarray) -> np.ndarray:
    return _softmax(w[:3] + w[3:] * np.log(p_model))
