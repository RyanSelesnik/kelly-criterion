"""Match probability models: fundamental ratings and cross-market consensus.

Fundamental models (no current-match odds):
- predict_league:              baseline independent Poisson goals model.
- predict_dixon_coles_league:  Dixon and Coles (1997) time-decayed Poisson with
                               low-score correlation rho + Shots-on-Target Poisson.
- pi_ratings:                  Constantinou and Fenton (2013) dynamic pi-ratings.
- gap_ratings:                 Wheatcroft (2020, 2021) Generalised Attacking
                               Performance (GAP) ratings on goals, shots, shots
                               on target, and corners.
- fit_fundamental_model:       regularised multinomial logistic combining all
                               causal fundamental signals.
- fit_hubacek_features:        feature-level decorrelation loss of Hubacek,
                               Sourek and Zelezny (2020), trained directly over
                               fundamental features.

Cross-market consensus (pre-match odds only, fitted strictly in sample):
- fit_consensus / predict_consensus:
                               10-parameter bounded log-linear consensus over
                               Power-devigged Pinnacle 1X2, market average, Bet365,
                               market max, Asian Handicap spread (PAHH - B365AHH),
                               Totals spread (P>2.5 - B365>2.5), and Pinnacle vig.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson

from kelly.data import OUTCOMES, devig_2way, devig_power

MAX_GOALS = 10
MIN_MATCHES = 8   # per team in the fit window before we trust its rating


def _fit_poisson(home, away, hg, ag, w, n_teams, ridge=1.0):
    """Weighted Poisson likelihood with analytic gradient."""
    def loss(x):
        mu, h, att, dfn = x[0], x[1], x[2:2 + n_teams], x[2 + n_teams:]
        lh = mu + h + att[home] - dfn[away]
        la = mu + att[away] - dfn[home]
        eh, ea = np.exp(np.clip(lh, -5.0, 5.0)), np.exp(np.clip(la, -5.0, 5.0))
        f = np.sum(w * (eh - hg * lh + ea - ag * la)) + ridge * (att @ att + dfn @ dfn)
        rh, ra = w * (eh - hg), w * (ea - ag)
        g = np.zeros_like(x)
        g[0] = rh.sum() + ra.sum()
        g[1] = rh.sum()
        g[2:2 + n_teams] = (np.bincount(home, rh, n_teams) + np.bincount(away, ra, n_teams)
                            + 2.0 * ridge * att)
        g[2 + n_teams:] = (-np.bincount(away, rh, n_teams) - np.bincount(home, ra, n_teams)
                           + 2.0 * ridge * dfn)
        return f, g
    return minimize(loss, np.zeros(2 + 2 * n_teams), jac=True, method="L-BFGS-B").x


def outcome_probs(lam_h: float, lam_a: float, rho: float = 0.0) -> np.ndarray:
    """P(home win, draw, away win) from Poisson means, with optional Dixon-Coles rho."""
    k = np.arange(MAX_GOALS + 1)
    grid = np.outer(poisson.pmf(k, lam_h), poisson.pmf(k, lam_a))
    if rho != 0.0:
        lo_r = max(-1.0 / max(lam_h, 1e-6), -1.0 / max(lam_a, 1e-6), -0.99)
        hi_r = min(1.0 / max(lam_h * lam_a, 1e-6), 0.99)
        r = float(np.clip(rho, lo_r * 0.95, hi_r * 0.95))
        grid[0, 0] *= (1.0 - lam_h * lam_a * r)
        grid[1, 0] *= (1.0 + lam_a * r)
        grid[0, 1] *= (1.0 + lam_h * r)
        grid[1, 1] *= (1.0 - r)
    p = np.array([np.tril(grid, -1).sum(), np.trace(grid), np.triu(grid, 1).sum()])
    p = np.clip(p, 1e-6, None)
    return p / p.sum()


def _fit_dc_rho(lam_h: np.ndarray, lam_a: np.ndarray, hg: np.ndarray,
                ag: np.ndarray, w: np.ndarray) -> float:
    """Profile MLE for Dixon-Coles low-score correlation parameter rho."""
    m00 = (hg == 0) & (ag == 0)
    m10 = (hg == 1) & (ag == 0)
    m01 = (hg == 0) & (ag == 1)
    m11 = (hg == 1) & (ag == 1)
    lh00, la00, w00 = lam_h[m00], lam_a[m00], w[m00]
    la10, w10 = lam_a[m10], w[m10]
    lh01, w01 = lam_h[m01], w[m01]
    w11_sum = float(w[m11].sum())

    def nll(r_arr):
        r = float(r_arr[0])
        t00 = 1.0 - lh00 * la00 * r
        t10 = 1.0 + la10 * r
        t01 = 1.0 + lh01 * r
        t11 = 1.0 - r
        if (t00 <= 1e-4).any() or (t10 <= 1e-4).any() or (t01 <= 1e-4).any() or t11 <= 1e-4:
            return 1e9
        return float(-(np.sum(w00 * np.log(t00)) + np.sum(w10 * np.log(t10))
                       + np.sum(w01 * np.log(t01)) + w11_sum * np.log(t11)))

    res = minimize(nll, x0=np.array([-0.08]), bounds=[(-0.35, 0.35)], method="L-BFGS-B")
    return float(res.x[0])


def predict_league(df: pd.DataFrame, half_life: float = 365.0,
                   window: float = 730.0) -> np.ndarray:
    """Baseline walk-forward independent Poisson goals model per league."""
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
        x = _fit_poisson(h, a, past["FTHG"].to_numpy(), past["FTAG"].to_numpy(),
                         np.exp(-xi * age), len(teams), ridge=1.0)
        mu, home, att, dfn = x[0], x[1], x[2:2 + len(teams)], x[2 + len(teams):]
        for i in np.flatnonzero(week == wk):
            ht, at = df["HomeTeam"].iat[i], df["AwayTeam"].iat[i]
            if counts.get(ht, 0) < MIN_MATCHES or counts.get(at, 0) < MIN_MATCHES:
                continue
            hi, ai = teams.get_loc(ht), teams.get_loc(at)
            out[i] = outcome_probs(np.exp(mu + home + att[hi] - dfn[ai]),
                                   np.exp(mu + att[ai] - dfn[hi]), rho=0.0)
    return out


def predict_dixon_coles_league(df: pd.DataFrame, half_life: float = 365.0,
                               window: float = 730.0) -> tuple[np.ndarray, np.ndarray]:
    """Walk-forward Dixon-Coles (+rho) goals model and Shots-on-Target Poisson means."""
    xi = np.log(2) / half_life
    n = len(df)
    p_dc = np.full((n, 3), np.nan)
    lam_feats = np.full((n, 4), np.nan)
    week = df["Date"].dt.to_period("W")
    has_sot = "HST" in df and "AST" in df

    for wk in week.unique():
        now = df.loc[week == wk, "Date"].min()
        past = df[(df["Date"] < now) & (df["Date"] >= now - pd.Timedelta(days=window))]
        if len(past) < 100:
            continue
        teams = pd.Index(pd.unique(past[["HomeTeam", "AwayTeam"]].to_numpy().ravel()))
        counts = pd.concat([past["HomeTeam"], past["AwayTeam"]]).value_counts()
        h, a = teams.get_indexer(past["HomeTeam"]), teams.get_indexer(past["AwayTeam"])
        age = (now - past["Date"]).dt.days.to_numpy()
        w = np.exp(-xi * age)
        hg, ag = past["FTHG"].to_numpy(), past["FTAG"].to_numpy()

        xg = _fit_poisson(h, a, hg, ag, w, len(teams), ridge=1.5)
        mu, home_adv, att, dfn = xg[0], xg[1], xg[2:2 + len(teams)], xg[2 + len(teams):]
        rho = _fit_dc_rho(np.exp(mu + home_adv + att[h] - dfn[a]),
                          np.exp(mu + att[a] - dfn[h]), hg, ag, w)

        sot_ok = False
        if has_sot:
            hst = pd.to_numeric(past["HST"], errors="coerce").to_numpy(dtype=float)
            ast = pd.to_numeric(past["AST"], errors="coerce").to_numpy(dtype=float)
            ok_s = np.isfinite(hst) & np.isfinite(ast)
            if ok_s.sum() >= 100:
                xs = _fit_poisson(h[ok_s], a[ok_s], hst[ok_s], ast[ok_s],
                                  w[ok_s], len(teams), ridge=2.0)
                mu_s, h_s, att_s, dfn_s = xs[0], xs[1], xs[2:2 + len(teams)], xs[2 + len(teams):]
                sot_ok = True

        for i in np.flatnonzero(week == wk):
            ht, at = df["HomeTeam"].iat[i], df["AwayTeam"].iat[i]
            if counts.get(ht, 0) < MIN_MATCHES or counts.get(at, 0) < MIN_MATCHES:
                continue
            hi, ai = teams.get_loc(ht), teams.get_loc(at)
            lh = float(np.exp(mu + home_adv + att[hi] - dfn[ai]))
            la = float(np.exp(mu + att[ai] - dfn[hi]))
            p_dc[i] = outcome_probs(lh, la, rho=rho)
            if sot_ok:
                sh = float(np.exp(mu_s + h_s + att_s[hi] - dfn_s[ai]))
                sa = float(np.exp(mu_s + att_s[ai] - dfn_s[hi]))
                lam_feats[i] = [lh, la, sh, sa]
            else:
                lam_feats[i] = [lh, la, np.nan, np.nan]
    return p_dc, lam_feats


def pi_ratings(df: pd.DataFrame, lam: float = 0.045, gamma: float = 0.70,
               c: float = 3.0, b: float = 10.0) -> np.ndarray:
    """Constantinou and Fenton (2013) dynamic pi-ratings (strictly causal)."""
    n = len(df)
    feats = np.zeros((n, 4))
    ratings: dict[tuple[str, str], list[float]] = {}
    leagues = df["League"].to_numpy()
    homes = df["HomeTeam"].to_numpy()
    aways = df["AwayTeam"].to_numpy()
    hg = df["FTHG"].to_numpy(dtype=float)
    ag = df["FTAG"].to_numpy(dtype=float)

    for i in range(n):
        lg, ht, at = leagues[i], homes[i], aways[i]
        rh = ratings.setdefault((lg, ht), [0.0, 0.0])
        ra = ratings.setdefault((lg, at), [0.0, 0.0])
        feats[i] = [rh[0], rh[1], ra[0], ra[1]]
        gh = np.sign(rh[0]) * (b ** (abs(rh[0]) / c) - 1.0)
        ga = np.sign(ra[1]) * (b ** (abs(ra[1]) / c) - 1.0)
        gd_exp = gh - ga
        gd_obs = hg[i] - ag[i]
        psi = c * np.log10(1.0 + abs(gd_obs - gd_exp))
        if gd_obs > gd_exp:
            psi_h, psi_a = psi, -psi
        elif gd_obs < gd_exp:
            psi_h, psi_a = -psi, psi
        else:
            psi_h = psi_a = 0.0
        dh, da = lam * psi_h, lam * psi_a
        rh[0] += dh
        rh[1] += dh * gamma
        ra[1] += da
        ra[0] += da * gamma
    return feats


def gap_ratings(df: pd.DataFrame, h_col: str, a_col: str,
                lam: float = 0.12, phi1: float = 0.5, phi2: float = 0.5) -> np.ndarray:
    """Wheatcroft (2020, 2021) Generalised Attacking Performance (GAP) ratings."""
    n = len(df)
    out = np.full((n, 2), np.nan)
    leagues = df["League"].to_numpy()
    homes = df["HomeTeam"].to_numpy()
    aways = df["AwayTeam"].to_numpy()
    hs = pd.to_numeric(df[h_col], errors="coerce").to_numpy(dtype=float) if h_col in df else np.full(n, np.nan)
    as_ = pd.to_numeric(df[a_col], errors="coerce").to_numpy(dtype=float) if a_col in df else np.full(n, np.nan)

    lg_sum: dict[tuple[str, str], float] = {}
    lg_cnt: dict[str, int] = {}
    ratings: dict[tuple[str, str], list[float]] = {}
    counts: dict[tuple[str, str], int] = {}

    for i in range(n):
        lg, ht, at = leagues[i], homes[i], aways[i]
        cnt = lg_cnt.get(lg, 0)
        init_h = lg_sum.get((lg, "h"), 0.0) / cnt if cnt else 1.0
        init_a = lg_sum.get((lg, "a"), 0.0) / cnt if cnt else 1.0
        rh = ratings.setdefault((lg, ht), [init_h, init_a, init_a, init_h])
        ra = ratings.setdefault((lg, at), [init_h, init_a, init_a, init_h])
        exp_h = 0.5 * (rh[0] + ra[3])
        exp_a = 0.5 * (ra[2] + rh[1])
        if counts.get((lg, ht), 0) >= 5 and counts.get((lg, at), 0) >= 5:
            out[i] = [exp_h, exp_a]
        sh, sa = hs[i], as_[i]
        if np.isfinite(sh) and np.isfinite(sa):
            lg_sum[(lg, "h")] = lg_sum.get((lg, "h"), 0.0) + sh
            lg_sum[(lg, "a")] = lg_sum.get((lg, "a"), 0.0) + sa
            lg_cnt[lg] = cnt + 1
            counts[(lg, ht)] = counts.get((lg, ht), 0) + 1
            counts[(lg, at)] = counts.get((lg, at), 0) + 1
            err_h, err_a = sh - exp_h, sa - exp_a
            rh[0] = max(0.0, rh[0] + lam * phi1 * err_h)
            rh[2] = max(0.0, rh[2] + lam * (1.0 - phi1) * err_h)
            ra[3] = max(0.0, ra[3] + lam * phi2 * err_h)
            ra[1] = max(0.0, ra[1] + lam * (1.0 - phi2) * err_h)
            ra[2] = max(0.0, ra[2] + lam * phi1 * err_a)
            ra[0] = max(0.0, ra[0] + lam * (1.0 - phi1) * err_a)
            rh[1] = max(0.0, rh[1] + lam * phi2 * err_a)
            rh[3] = max(0.0, rh[3] + lam * (1.0 - phi2) * err_a)
    return out


def _softmax(z: np.ndarray) -> np.ndarray:
    z = np.exp(z - z.max(axis=1, keepdims=True))
    return z / z.sum(axis=1, keepdims=True)


def build_fundamental_features(df: pd.DataFrame, p_dc: np.ndarray,
                               lam_feats: np.ndarray) -> np.ndarray:
    """Assemble strictly causal fundamental feature matrix (no current-match odds)."""
    pi_r = pi_ratings(df)
    gap_g = gap_ratings(df, "FTHG", "FTAG", lam=0.10)
    gap_s = gap_ratings(df, "HS", "AS", lam=0.12)
    gap_st = gap_ratings(df, "HST", "AST", lam=0.12)
    gap_c = gap_ratings(df, "HC", "AC", lam=0.12)
    return np.column_stack([
        np.log(np.clip(p_dc, 1e-6, 1.0)),
        lam_feats,
        lam_feats[:, 0] - lam_feats[:, 1],
        lam_feats[:, 2] - lam_feats[:, 3],
        pi_r, pi_r[:, 0] - pi_r[:, 3],
        gap_g, gap_s, gap_st, gap_c,
        gap_st[:, 0] - gap_st[:, 1],
        gap_s[:, 0] - gap_s[:, 1],
    ])


def _standardise(X_tr: np.ndarray, X_te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    med = np.nanmedian(X_tr, axis=0)
    A = np.where(np.isnan(X_tr), med, X_tr)
    B = np.where(np.isnan(X_te), med, X_te)
    mu = A.mean(axis=0)
    sd = np.where(A.std(axis=0) < 1e-8, 1.0, A.std(axis=0))
    return (np.column_stack([np.ones(len(A)), (A - mu) / sd]),
            np.column_stack([np.ones(len(B)), (B - mu) / sd]))


def fit_fundamental_model(X_tr: np.ndarray, y_tr: np.ndarray,
                          X_eval: np.ndarray, l2: float = 2e-2) -> np.ndarray:
    """Regularised multinomial logistic regression over fundamental features."""
    A, B = _standardise(X_tr, X_eval)
    N, D = A.shape
    Y = np.eye(3)[y_tr]

    def loss_grad(theta):
        W = theta.reshape(D, 3)
        P = _softmax(A @ W)
        W_reg = W.copy()
        W_reg[0] = 0.0
        nll = -np.mean(np.sum(Y * np.log(np.clip(P, 1e-12, 1.0)), axis=1)) + 0.5 * l2 * np.sum(W_reg**2)
        grad = (A.T @ (P - Y)) / N + l2 * W_reg
        return float(nll), grad.ravel()

    W = minimize(loss_grad, np.zeros(D * 3), jac=True, method="L-BFGS-B").x.reshape(D, 3)
    return _softmax(B @ W)


def fit_hubacek_features(X_tr: np.ndarray, y_tr: np.ndarray, p_market_tr: np.ndarray,
                         X_eval: np.ndarray, gamma: float, l2: float = 2e-2) -> np.ndarray:
    """Feature-level decorrelation loss (Hubacek, Sourek and Zelezny, 2020):

        mean over matches of sum_k [ (t_k - r_k)^2 - gamma * (t_k - m_k)^2 ]

    Trained directly over fundamental feature weights W rather than post-hoc scalars.
    """
    A, B = _standardise(X_tr, X_eval)
    N, D = A.shape
    Y = np.eye(3)[y_tr]

    def loss_grad(theta):
        W = theta.reshape(D, 3)
        T = _softmax(A @ W)
        W_reg = W.copy()
        W_reg[0] = 0.0
        val = np.mean(np.sum((T - Y) ** 2 - gamma * (T - p_market_tr) ** 2, axis=1)) + 0.5 * l2 * np.sum(W_reg**2)
        gT = (2.0 / N) * ((T - Y) - gamma * (T - p_market_tr))
        gZ = T * (gT - np.sum(T * gT, axis=1, keepdims=True))
        gW = A.T @ gZ + l2 * W_reg
        return float(val), gW.ravel()

    W = minimize(loss_grad, np.zeros(D * 3), jac=True, method="L-BFGS-B").x.reshape(D, 3)
    return _softmax(B @ W)


def extract_consensus_features(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Pre-match multi-bookmaker and cross-market (AH, O/U 2.5) features."""
    ps_o = np.column_stack([df[f"PS{o}"].to_numpy(dtype=float) for o in OUTCOMES])
    b365_o = np.column_stack([df[f"B365{o}"].to_numpy(dtype=float) for o in OUTCOMES])
    avg_o = np.column_stack([pd.to_numeric(df[f"Avg{o}"], errors="coerce").to_numpy(dtype=float)
                             if f"Avg{o}" in df else df[f"PS{o}"].to_numpy(dtype=float)
                             for o in OUTCOMES])
    max_o = np.column_stack([pd.to_numeric(df[f"Max{o}"], errors="coerce").to_numpy(dtype=float)
                             if f"Max{o}" in df else df[f"PS{o}"].to_numpy(dtype=float)
                             for o in OUTCOMES])
    # Fallback to PS where Avg/Max are missing (e.g. 2018/19 warm-up)
    avg_o = np.where(np.isfinite(avg_o) & (avg_o > 1.0), avg_o, ps_o)
    max_o = np.where(np.isfinite(max_o) & (max_o > 1.0), max_o, ps_o)

    ps_pow = devig_power(ps_o)
    avg_pow = devig_power(avg_o)
    b365_pow = devig_power(b365_o)
    max_inv = 1.0 / np.clip(max_o, 1.001, None)

    p_ah_ps = devig_2way(df["PAHH"], df["PAHA"]) if "PAHH" in df else np.full(len(df), np.nan)
    p_ah_b365 = devig_2way(df["B365AHH"], df["B365AHA"]) if "B365AHH" in df else np.full(len(df), np.nan)
    p_ou_ps = devig_2way(df["P>2.5"], df["P<2.5"]) if "P>2.5" in df else np.full(len(df), np.nan)
    p_ou_b365 = devig_2way(df["B365>2.5"], df["B365<2.5"]) if "B365>2.5" in df else np.full(len(df), np.nan)

    return {
        "log_ps": np.log(np.clip(ps_pow, 1e-6, 1.0)),
        "log_avg": np.log(np.clip(avg_pow, 1e-6, 1.0)),
        "log_b365": np.log(np.clip(b365_pow, 1e-6, 1.0)),
        "log_max": np.log(np.clip(max_inv, 1e-6, 1.0)),
        "ah_diff": np.nan_to_num(p_ah_ps - p_ah_b365, nan=0.0),
        "ou_diff": np.nan_to_num(p_ou_ps - p_ou_b365, nan=0.0),
        "ps_ov": (1.0 / ps_o).sum(axis=1) - 1.0,
    }


def _consensus_logits(feats: dict[str, np.ndarray], mask: np.ndarray, theta: np.ndarray) -> np.ndarray:
    a = np.array([0.0, theta[0], theta[1]])
    w_ps, w_avg, w_b365, w_max = theta[2:6]
    w_ah_h, w_ah_a, w_ou_d, w_ov_d = theta[6:10]
    Z = (a[None, :]
         + w_ps * feats["log_ps"][mask]
         + w_avg * feats["log_avg"][mask]
         + w_b365 * feats["log_b365"][mask]
         + w_max * feats["log_max"][mask])
    Z[:, 0] += w_ah_h * feats["ah_diff"][mask]
    Z[:, 2] -= w_ah_a * feats["ah_diff"][mask]
    Z[:, 1] += w_ou_d * feats["ou_diff"][mask] + w_ov_d * feats["ps_ov"][mask]
    return Z


def fit_consensus(feats: dict[str, np.ndarray], mask: np.ndarray,
                  target_p: np.ndarray, l2: float = 1e-4) -> np.ndarray:
    """Fit 10-parameter bounded Cross-Market Bayesian Consensus strictly in sample."""
    bounds = [(-0.2, 0.2)] * 2 + [(0.0, 1.2)] * 4 + [(-1.0, 1.0)] * 4

    def loss(theta):
        P = _softmax(_consensus_logits(feats, mask, theta))
        kl = -np.mean(np.sum(target_p * np.log(np.clip(P, 1e-12, 1.0)), axis=1))
        return float(kl + 0.5 * l2 * np.sum(theta[6:] ** 2))

    x0 = np.array([0.0, 0.0, 0.5, 0.4, 0.05, 0.05, 0.0, 0.0, 0.0, 0.0])
    return minimize(loss, x0, method="L-BFGS-B", bounds=bounds).x


def predict_consensus(feats: dict[str, np.ndarray], mask: np.ndarray,
                      theta: np.ndarray) -> np.ndarray:
    return _softmax(_consensus_logits(feats, mask, theta))


def pool(p_market: np.ndarray, p_model: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Log-linear pool; falls back to the market where the model has no view."""
    p_model = np.where(np.isnan(p_model), p_market, p_model)
    z = w[0] * np.log(np.clip(p_market, 1e-6, 1.0)) + w[1] * np.log(np.clip(p_model, 1e-6, 1.0))
    return _softmax(z)


def fit_pool(p_market: np.ndarray, p_model: np.ndarray, result: np.ndarray) -> np.ndarray:
    """Pooling weights that maximise the log-likelihood of the results."""
    ok = ~np.isnan(p_model).any(axis=1)
    def nll(w):
        p = pool(p_market[ok], p_model[ok], w)
        return float(-np.log(np.clip(p[np.arange(ok.sum()), result[ok]], 1e-12, 1.0)).mean())
    return minimize(nll, x0=np.array([1.0, 0.0]), method="Nelder-Mead").x
