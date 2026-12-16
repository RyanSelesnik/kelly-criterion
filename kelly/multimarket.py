"""Multi-market simultaneous portfolio: 1X2 + Asian Handicap + Over/Under 2.5.

Combines all three pre-match markets available at Bet365 across 22 European
leagues (~45,400 train+test matches):
  1. 1X2 (Home / Draw / Away): 10-parameter Cross-Market Bayesian Consensus
     fitted strictly in sample (2019/20 to 2021/22).
  2. Over/Under 2.5 Goals: 5-parameter bounded Close-KL Consensus fitted
     strictly in sample (line is fixed at 2.5, so no truncation bias).
  3. Asian Handicap (exact quarter-ball and whole-ball settlement): zero-intercept
     convex logit consensus transferring the in-sample Pinnacle/Avg sharpness
     ratio from the untruncated 1X2+O/U models (avoiding same-line collider bias).

Simultaneous matchday sizing handles intra-match correlation via comonotonic
directional uniforms (1X2 and AH share the same goal-difference rank) paired
with a Gaussian copula for O/U 2.5, plus exact quarter-ball/whole-ball push and
half-win/half-loss probabilities calibrated in sample.

Run with `uv run python -m kelly.multimarket`.
"""

import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

from kelly.data import LEAGUES, OUT, OUTCOMES, TEST, TRAIN, devig_2way, devig_power, load, matches
from kelly.evaluate import (
    clustered_bootstrap_ci, fit_winners_curse, resample, shrink_winners_curse,
    summarise,
)
from kelly.model import extract_consensus_features, fit_consensus, predict_consensus
from kelly.plots import plot_multimarket
from kelly.sizing import joint_kelly, joint_risk_kelly

warnings.filterwarnings("ignore")


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def ah_return(gd: np.ndarray, line: np.ndarray, odds: np.ndarray,
              side: np.ndarray) -> np.ndarray:
    """Exact Asian Handicap net return per unit stake (half, whole, quarter-ball).

    side == 0: Home (gd + line); side == 1: Away (-gd - line).
    """
    diff = np.where(side == 0, gd + line, -gd - line)
    return np.where(diff >= 0.49, odds - 1.0,
           np.where(diff >= 0.24, 0.5 * (odds - 1.0),
           np.where(diff > -0.24, 0.0,
           np.where(diff > -0.49, -0.5, -1.0))))


def extract_ou_features(df: pd.DataFrame) -> dict[str, np.ndarray]:
    p_ps = devig_2way(df["P>2.5"], df["P<2.5"])
    p_avg = devig_2way(df["Avg>2.5"], df["Avg<2.5"])
    p_b365 = devig_2way(df["B365>2.5"], df["B365<2.5"])
    p_max = devig_2way(df["Max>2.5"], df["Max<2.5"])
    p_close = devig_2way(df["PC>2.5"], df["PC<2.5"])
    o1 = pd.to_numeric(df["B365>2.5"], errors="coerce").to_numpy(dtype=float)
    o2 = pd.to_numeric(df["B365<2.5"], errors="coerce").to_numpy(dtype=float)
    ok = np.isfinite(p_ps) & np.isfinite(p_avg) & np.isfinite(p_b365) & (o1 > 1.0) & (o2 > 1.0)
    p_max = np.where(np.isfinite(p_max), p_max, p_avg)
    return {
        "l_ps": _logit(np.where(ok, p_ps, 0.5)),
        "l_avg": _logit(np.where(ok, p_avg, 0.5)),
        "l_b365": _logit(np.where(ok, p_b365, 0.5)),
        "l_max": _logit(np.where(ok, p_max, 0.5)),
        "p_close": p_close,
        "odds": np.column_stack([o1, o2]),
        "ok": ok,
    }


def fit_ou_consensus(f: dict, mask: np.ndarray, target_p: np.ndarray) -> np.ndarray:
    """5-parameter bounded logistic consensus for O/U 2.5 (exact analytic gradient)."""
    X = np.column_stack([
        np.ones(mask.sum()), f["l_ps"][mask], f["l_avg"][mask],
        f["l_b365"][mask], f["l_max"][mask],
    ])
    N = len(X)
    bounds = [(-0.15, 0.15)] + [(0.0, 1.2)] * 4

    def loss_grad(th):
        p = _sigmoid(X @ th)
        kl = -np.mean(target_p * np.log(np.clip(p, 1e-12, 1.0))
                      + (1.0 - target_p) * np.log(np.clip(1.0 - p, 1e-12, 1.0)))
        grad = (X.T @ (p - target_p)) / N
        return float(kl), grad

    return minimize(loss_grad, np.array([0.0, 0.6, 0.3, 0.05, 0.05]),
                    jac=True, method="L-BFGS-B", bounds=bounds).x


def pred_ou_consensus(f: dict, mask: np.ndarray, th: np.ndarray) -> np.ndarray:
    X = np.column_stack([
        np.ones(mask.sum()), f["l_ps"][mask], f["l_avg"][mask],
        f["l_b365"][mask], f["l_max"][mask],
    ])
    p1 = _sigmoid(X @ th)
    return np.column_stack([p1, 1.0 - p1])


def extract_ah_probs(df: pd.DataFrame, w_ps: float) -> dict[str, np.ndarray]:
    """Collider-free AH consensus transferring in-sample PS/(PS+Avg) sharpness ratio."""
    p_ps = devig_2way(df["PAHH"], df["PAHA"])
    p_avg = devig_2way(df["AvgAHH"], df["AvgAHA"])
    p_close = devig_2way(df["PCAHH"], df["PCAHA"])
    o1 = pd.to_numeric(df["B365AHH"], errors="coerce").to_numpy(dtype=float)
    o2 = pd.to_numeric(df["B365AHA"], errors="coerce").to_numpy(dtype=float)
    line = pd.to_numeric(df["AHh"], errors="coerce").to_numpy(dtype=float)
    line_c = pd.to_numeric(df["AHCh"], errors="coerce").to_numpy(dtype=float)
    ok = (np.isfinite(p_ps) & np.isfinite(p_avg) & np.isfinite(line)
          & (o1 > 1.0) & (o2 > 1.0))
    p_h = _sigmoid(w_ps * _logit(np.where(ok, p_ps, 0.5))
                   + (1.0 - w_ps) * _logit(np.where(ok, p_avg, 0.5)))
    return {
        "p": np.column_stack([p_h, 1.0 - p_h]),
        "p_close": p_close,
        "odds": np.column_stack([o1, o2]),
        "line": line,
        "line_close": line_c,
        "ok": ok,
    }


def shrink_2way_wc(p: np.ndarray, odds: np.ndarray, a: float, b: float) -> np.ndarray:
    """Apply Empirical-Bayes Winner's Curse shrinkage to 2-way positive-EV outcomes."""
    out = p.copy()
    for i in range(len(p)):
        ev_i = p[i] * odds[i] - 1.0
        pos = ev_i > 0.0
        if pos.any():
            c = int(np.argmax(ev_i))
            new_ev = a + b * ev_i[c]
            p_new = float(np.clip((1.0 + new_ev) / odds[i, c], 1e-4, 0.999))
            out[i, c] = p_new
            out[i, 1 - c] = 1.0 - p_new
    return out


def build_multimarket_day_scenarios(day_bets: list[dict], push_whole: float,
                                    half_quarter: float, rho_dir_tot: float,
                                    n_saa: int = 2048, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Correlated antithetic SAA scenario matrix for simultaneous multi-market bets.

    Bets on the same match share a comonotonic directional uniform u_dir (so 1X2
    and Asian Handicap are 100% rank-correlated, preventing double-betting) and
    a Gaussian-copula correlated uniform u_tot for O/U 2.5. Whole-ball and
    quarter-ball AH bets use calibrated push / half-win / half-loss payoffs.
    """
    M = len(day_bets)
    if M == 0:
        return np.array([1.0]), np.ones((1, 1))

    match_ids = list(dict.fromkeys(b["match_idx"] for b in day_bets))
    K = len(match_ids)
    mid_to_k = {mid: k for k, mid in enumerate(match_ids)}

    rng = np.random.default_rng(seed)
    half = n_saa // 2
    # Antithetic Latin-Hypercube stratified uniforms so EVERY bet's marginal win
    # probability matches its exact consensus probability to within < 1/n_saa!
    u1_h = (np.arange(half)[:, None] + rng.random((half, K))) / half
    u2_h = (np.arange(half)[:, None] + rng.random((half, K))) / half
    for k in range(K):
        rng.shuffle(u1_h[:, k])
        rng.shuffle(u2_h[:, k])
    u_dir = np.vstack([u1_h, 1.0 - u1_h])
    u_ind = np.vstack([u2_h, 1.0 - u2_h])
    S = len(u_dir)
    # Gaussian copula with exact rank-uniform marginal matching for O/U 2.5
    z1 = norm.ppf(np.clip(u_dir, 1e-6, 1.0 - 1e-6))
    z_ind = norm.ppf(np.clip(u_ind, 1e-6, 1.0 - 1e-6))
    z2 = rho_dir_tot * z1 + np.sqrt(max(1.0 - rho_dir_tot**2, 1e-6)) * z_ind
    u_tot = np.empty_like(z2)
    for k in range(K):
        order = np.argsort(z2[:, k])
        ranks = np.empty(S, dtype=float)
        ranks[order] = (np.arange(S) + 0.5) / S
        u_tot[:, k] = ranks
    R = np.zeros((S, M + 1))
    for col, bet in enumerate(day_bets):
        k = mid_to_k[bet["match_idx"]]
        mkt, side, odds = bet["market"], bet["side"], bet["odds"]
        if mkt == "1X2":
            p_vec = bet["p_vec"]  # (H, D, A)
            u = u_dir[:, k]
            # Higher u_dir = more favourable to Home: [0, pA) Away, [pA, pA+pD) Draw, [pA+pD, 1] Home
            if side == 0:
                win = u >= (p_vec[2] + p_vec[1])
            elif side == 1:
                win = (u >= p_vec[2]) & (u < (p_vec[2] + p_vec[1]))
            else:
                win = u < p_vec[2]
            R[win, col] = odds
        elif mkt == "AH":
            q = bet["p_side"]  # conditional win probability (excluding push)
            u = u_dir[:, k]
            rem = abs(round(bet["line"] * 4)) % 4
            # Map u_dir monotonically (Home wins on top tail, Away on bottom tail)
            u_eff = u if side == 0 else (1.0 - u)
            if rem == 2:  # half-ball (.5): binary win/loss
                R[u_eff >= (1.0 - q), col] = odds
            elif rem == 0:  # whole-ball (.0): push prob = push_whole
                p_loss = (1.0 - push_whole) * (1.0 - q)
                p_push = push_whole
                R[(u_eff >= p_loss) & (u_eff < p_loss + p_push), col] = 1.0
                R[u_eff >= p_loss + p_push, col] = odds
            else:  # quarter-ball (.25 / .75): exact EV-preserving half-win / half-loss band
                h = half_quarter
                signed_line = bet["line"] if side == 0 else -bet["line"]
                # signed_line == -0.25 (mod 1 == 0.75 -> rem 3) => half-loss (0.5); +0.25 => half-win (0.5*(1+odds))
                mid_pay = 0.5 if (round(signed_line * 4) % 4 == 3) else 0.5 * (1.0 + odds)
                # Solve (1 - t_win)*odds + h*mid_pay = q*odds exactly (so fair bet has E[R] == 1.0000)
                t_win = float(np.clip(1.0 - q + h * (mid_pay / odds), h, 1.0))
                t_mid = max(0.0, t_win - h)
                R[(u_eff >= t_mid) & (u_eff < t_win), col] = mid_pay
                R[u_eff >= t_win, col] = odds
        elif mkt == "OU":
            q = bet["p_side"]
            u = u_tot[:, k]
            win = (u >= (1.0 - q)) if side == 0 else (u < q)
            R[win, col] = odds
    R[:, -1] = 1.0
    return np.full(S, 1.0 / S), R


def simulate_multimarket(dates: np.ndarray, bets_by_date: dict, sizer_kind: str,
                         push_whole: float, half_quarter: float, rho_dir_tot: float,
                         **kw) -> dict:
    """Calendar-aligned simultaneous multi-market bankroll simulation."""
    wealth, path, factors, total_bets = 1.0, [1.0], [], 0
    for dt in pd.unique(dates):
        day_bets = bets_by_date.get(dt, [])
        if not day_bets:
            path.append(wealth)
            continue
        seed = int(pd.Timestamp(dt).value % 100_000)
        p_s, R = build_multimarket_day_scenarios(
            day_bets, push_whole, half_quarter, rho_dir_tot, n_saa=2048, seed=seed)
        if sizer_kind == "kelly":
            b = joint_kelly(p_s, R, f=kw.get("f", 1.0))
        elif sizer_kind == "risk_kelly":
            b = joint_risk_kelly(p_s, R, alpha=kw.get("alpha", 0.7), beta=kw.get("beta", 0.1))
        else:
            raise ValueError(sizer_kind)
        mult = float(b[-1])
        for col, bet in enumerate(day_bets):
            if b[col] > 0.0:
                total_bets += 1
                mult += float(b[col] * (1.0 + bet["realised_ret"]))
        wealth *= mult
        factors.append(mult)
        path.append(wealth)
    return summarise(np.array(path), total_bets, factors=np.array(factors))


def main() -> None:
    OUT.mkdir(exist_ok=True)
    df = load(TRAIN + TEST, LEAGUES)
    m = matches(df, devig="power")
    seasons = m["season"]
    train, test = np.isin(seasons, TRAIN), np.isin(seasons, TEST)
    dates = m["date"]
    gd = (df["FTHG"] - df["FTAG"]).to_numpy(dtype=float)
    tot = (df["FTHG"] + df["FTAG"]).to_numpy(dtype=float)
    y_ou = (tot <= 2).astype(int)  # 0 = Over 2.5, 1 = Under 2.5

    # 1. Fit 1X2 and O/U 2.5 consensus strictly on TRAIN
    f1 = extract_consensus_features(df)
    th1 = fit_consensus(f1, train, m["p_close"][train])
    p1_all = predict_consensus(f1, np.ones(len(df), dtype=bool), th1)

    fou = extract_ou_features(df)
    tr_ou = train & fou["ok"] & np.isfinite(fou["p_close"])
    thou = fit_ou_consensus(fou, tr_ou, fou["p_close"][tr_ou])
    pou_all = pred_ou_consensus(fou, np.ones(len(df), dtype=bool), thou)

    # Transfer untruncated PS/(PS+Avg) sharpness ratio from TRAIN 1X2 & O/U to AH
    r_1x2 = th1[2] / (th1[2] + th1[3])
    r_ou = thou[1] / (thou[1] + thou[2])
    w_ps_ah = float(0.5 * (r_1x2 + r_ou))
    fah = extract_ah_probs(df, w_ps=w_ps_ah)
    print(f"TRAIN sharpness ratios: 1X2={r_1x2:.3f}, O/U={r_ou:.3f} -> AH transferred w_PS={w_ps_ah:.3f}")

    # 2. Calibrate Winner's Curse shrinkage strictly on TRAIN 3-fold OOF
    p1_oof = np.zeros((train.sum(), 3))
    pou_oof = np.full((train.sum(), 2), np.nan)
    tr_seasons = seasons[train]
    for s in TRAIN:
        m_tr, m_va = train & (seasons != s), train & (seasons == s)
        p1_oof[tr_seasons == s] = predict_consensus(f1, m_va, fit_consensus(f1, m_tr, m["p_close"][m_tr]))
        m_tr_ou = m_tr & fou["ok"] & np.isfinite(fou["p_close"])
        pou_oof[tr_seasons == s] = pred_ou_consensus(fou, m_va, fit_ou_consensus(fou, m_tr_ou, fou["p_close"][m_tr_ou]))

    a1, b1 = fit_winners_curse(p1_oof, m["p_close"][train], m["odds"][train])
    ok_ou_tr = fou["ok"][train] & np.isfinite(fou["p_close"][train])
    pc_ou_tr = np.column_stack([fou["p_close"][train][ok_ou_tr], 1.0 - fou["p_close"][train][ok_ou_tr]])
    a_ou, b_ou = fit_winners_curse(pou_oof[ok_ou_tr], pc_ou_tr, fou["odds"][train][ok_ou_tr])
    # Conservative Winner's Curse slope for AH (average of 1X2 & O/U slopes, zero intercept)
    b_ah = float(0.5 * (b1 + b_ou))
    print(f"TRAIN OOF Winner's Curse slopes: 1X2={b1:.3f} (a={a1:+.4f}), O/U={b_ou:.3f} (a={a_ou:+.4f}), AH={b_ah:.3f}")

    # Calibrate AH push / half-win rates and intra-match (dir, tot) rank correlation strictly on TRAIN
    ok_ah_tr = train & fah["ok"]
    rem_tr = np.abs(np.round(fah["line"][ok_ah_tr] * 4)) % 4
    diff_tr = gd[ok_ah_tr] + fah["line"][ok_ah_tr]
    push_whole = float(np.mean(np.abs(diff_tr[rem_tr == 0]) < 0.01))
    half_quarter = float(np.mean(np.abs(np.abs(diff_tr[(rem_tr == 1) | (rem_tr == 3)]) - 0.25) < 0.01))
    # Empirical rank correlation between (gd) and (tot >= 3) on TRAIN
    rho_dir_tot = float(np.corrcoef(gd[train], (tot[train] >= 3).astype(float))[0, 1])
    print(f"TRAIN structural params: push_whole={push_whole:.3f}, half_quarter={half_quarter:.3f}, rho(GD, O2.5)={rho_dir_tot:+.3f}")

    # 3. Evaluate strictly out of sample on TEST (2022/23 - 2024/25)
    p1_te = p1_all[test]
    pou_te = pou_all[test]
    pah_te = fah["p"][test]
    p1_sh = shrink_winners_curse(p1_te, m["odds"][test], a1, b1)
    pou_sh = shrink_2way_wc(pou_te, fou["odds"][test], a_ou, b_ou)
    pah_sh = shrink_2way_wc(pah_te, fah["odds"][test], 0.0, b_ah)

    te_idx = np.flatnonzero(test)
    dates_te = dates[test]
    seasons_te = seasons[test]
    o1_te, r1_te, pc1_te = m["odds"][test], m["result"][test], m["p_close"][test]
    oou_te, ok_ou_te, pcou_te = fou["odds"][test], fou["ok"][test], fou["p_close"][test]
    oah_te, ok_ah_te, lah_te, lahc_te, pcah_te = (
        fah["odds"][test], fah["ok"][test], fah["line"][test], fah["line_close"][test], fah["p_close"][test]
    )
    gd_te, you_te = gd[test], y_ou[test]

    # Collect per-market and combined out-of-sample flat bets (EV > 0%, plus odds-cap <= 6.0 ablation!)
    def collect_bets(min_ev_1x2=0.0, min_ev_ah=0.0, min_ev_ou=0.0,
                     max_odds=100.0, dedup_dir=True, use_shrunk=False):
        """Return list of bet dicts and dict grouped by date."""
        all_bets = []
        by_date: dict = {}
        p1_s = p1_sh if use_shrunk else p1_te
        pou_s = pou_sh if use_shrunk else pou_te
        pah_s = pah_sh if use_shrunk else pah_te

        for i in range(len(te_idx)):
            dt = dates_te[i]
            dir_cands = []
            # 1X2 candidates
            ev1 = p1_te[i] * o1_te[i] - 1.0
            for c in range(3):
                if ev1[c] > min_ev_1x2 and o1_te[i, c] <= max_odds and (p1_s[i, c] * o1_te[i, c] > 1.0):
                    ret = float(o1_te[i, c] - 1.0 if r1_te[i] == c else -1.0)
                    clv = float(pc1_te[i, c] * o1_te[i, c] - 1.0)
                    dir_cands.append({
                        "match_idx": i, "date": dt, "season": seasons_te[i],
                        "market": "1X2", "side": c, "odds": float(o1_te[i, c]),
                        "ev": float(ev1[c]), "clv": clv, "realised_ret": ret,
                        "p_vec": p1_s[i], "p_side": float(p1_s[i, c]),
                    })
            # AH candidates
            if ok_ah_te[i]:
                ev_ah = pah_te[i] * oah_te[i] - 1.0
                for c in range(2):
                    if ev_ah[c] > min_ev_ah and oah_te[i, c] <= max_odds and (pah_s[i, c] * oah_te[i, c] > 1.0):
                        ret = float(ah_return(np.array([gd_te[i]]), np.array([lah_te[i]]),
                                              np.array([oah_te[i, c]]), np.array([c]))[0])
                        # Beat close indicator for AH (including line moves!)
                        beat = (lahc_te[i] < lah_te[i]) if c == 0 else (lahc_te[i] > lah_te[i])
                        if lahc_te[i] == lah_te[i] and np.isfinite(pcah_te[i]):
                            pc_s = pcah_te[i] if c == 0 else (1.0 - pcah_te[i])
                            clv = float(pc_s * oah_te[i, c] - 1.0)
                        else:
                            clv = np.nan
                        dir_cands.append({
                            "match_idx": i, "date": dt, "season": seasons_te[i],
                            "market": "AH", "side": c, "odds": float(oah_te[i, c]),
                            "ev": float(ev_ah[c]), "clv": clv, "realised_ret": ret,
                            "line": float(lah_te[i]), "p_side": float(pah_s[i, c]),
                            "beat_close": bool(beat or (np.isfinite(clv) and clv > 0)),
                        })
            if dedup_dir and len(dir_cands) > 1:
                # Keep single highest-EV directional bet per match (for flat-stake portfolio;
                # correlated SAA also handles both simultaneously!)
                dir_cands = [max(dir_cands, key=lambda b: b["ev"])]
            for b in dir_cands:
                all_bets.append(b)
                by_date.setdefault(dt, []).append(b)

            # O/U 2.5 candidates
            if ok_ou_te[i]:
                ev_ou = pou_te[i] * oou_te[i] - 1.0
                for c in range(2):
                    if ev_ou[c] > min_ev_ou and oou_te[i, c] <= max_odds and (pou_s[i, c] * oou_te[i, c] > 1.0):
                        ret = float(oou_te[i, c] - 1.0 if you_te[i] == c else -1.0)
                        pc_s = pcou_te[i] if c == 0 else (1.0 - pcou_te[i])
                        clv = float(pc_s * oou_te[i, c] - 1.0) if np.isfinite(pc_s) else np.nan
                        b = {
                            "match_idx": i, "date": dt, "season": seasons_te[i],
                            "market": "OU", "side": c, "odds": float(oou_te[i, c]),
                            "ev": float(ev_ou[c]), "clv": clv, "realised_ret": ret,
                            "p_side": float(pou_s[i, c]),
                        }
                        all_bets.append(b)
                        by_date.setdefault(dt, []).append(b)
        return all_bets, by_date

    def summarise_flat(label: str, bets: list[dict]) -> dict:
        rets = np.array([b["realised_ret"] for b in bets])
        odds = np.array([b["odds"] for b in bets])
        dts = np.array([b["date"] for b in bets])
        clvs = np.array([b["clv"] for b in bets if np.isfinite(b["clv"])])
        r_lo, r_hi = clustered_bootstrap_ci(rets, dts, n=5000)
        t_stat = float(rets.mean() / (rets.std() / np.sqrt(len(rets)))) if len(rets) > 1 else 0.0
        # Per-season ROI
        s_rois = {s: float(np.mean([b["realised_ret"] for b in bets if b["season"] == s])) for s in TEST}
        return {
            "label": label, "bets": len(bets), "avg_odds": float(odds.mean()),
            "clv": float(clvs.mean()) if len(clvs) else np.nan,
            "roi": float(rets.mean()), "roi_lo": r_lo, "roi_hi": r_hi,
            "t_stat": t_stat, "s2223": s_rois["2223"], "s2324": s_rois["2324"], "s2425": s_rois["2425"],
        }

    print("\n=== OUT-OF-SAMPLE MULTI-MARKET FLAT-STAKE RESULTS (TEST 2022/23 - 2024/25) ===")
    bets_1x2, by_d_1x2 = collect_bets(0.0, 9.0, 9.0, dedup_dir=False, use_shrunk=False)
    bets_ah, _ = collect_bets(9.0, 0.0, 9.0, dedup_dir=False, use_shrunk=False)
    bets_ou, _ = collect_bets(9.0, 9.0, 0.0, dedup_dir=False, use_shrunk=False)
    bets_comb_flat, _ = collect_bets(0.0, 0.0, 0.0, dedup_dir=True, use_shrunk=False)
    bets_comb_cap, _ = collect_bets(0.0, 0.0, 0.0, max_odds=6.0, dedup_dir=True, use_shrunk=False)

    flat_rows = [
        summarise_flat("1X2 Consensus (EV > 0%)", bets_1x2),
        summarise_flat("Asian Handicap (EV > 0%)", bets_ah),
        summarise_flat("O/U 2.5 Consensus (EV > 0%)", bets_ou),
        summarise_flat("Combined 3-Market (EV > 0%)", bets_comb_flat),
        summarise_flat("Combined 3-Market (odds <= 6)", bets_comb_cap),
    ]
    flat_df = pd.DataFrame(flat_rows)
    print(flat_df[["label", "bets", "avg_odds", "clv", "roi", "roi_lo", "roi_hi", "t_stat", "s2223", "s2324", "s2425"]]
          .round(4).to_string(index=False))
    flat_df.to_csv(OUT / "multimarket_flat.csv", index=False)

    # 4. Correlated Simultaneous Matchday Sizing (ALL 3 markets jointly via stratified copula SAA!)
    print("\n=== CORRELATED SIMULTANEOUS MULTI-MARKET SIZING (TEST 2022/23 - 2024/25) ===")
    _, by_d_all_raw = collect_bets(0.0, 0.0, 0.0, dedup_dir=True, use_shrunk=False)
    _, by_d_all_sh = collect_bets(0.0, 0.0, 0.0, dedup_dir=True, use_shrunk=True)
    _, by_d_1x2_sh = collect_bets(0.0, 9.0, 9.0, dedup_dir=True, use_shrunk=True)
    _, by_d_cap_sh = collect_bets(0.0, 0.0, 0.0, max_odds=6.0, dedup_dir=True, use_shrunk=True)

    sizing_rows = []
    runs_for_plot = {}
    configs = [
        ("1X2 only (WC-shrunk, 0.25x Kelly)", by_d_1x2_sh, "kelly", {"f": 0.25}),
        ("Multi-Mkt Raw Joint Full Kelly", by_d_all_raw, "kelly", {"f": 1.0}),
        ("Multi-Mkt WC-Shrunk Full Kelly", by_d_all_sh, "kelly", {"f": 1.0}),
        ("Multi-Mkt WC-Shrunk 0.5x Kelly", by_d_all_sh, "kelly", {"f": 0.5}),
        ("Multi-Mkt WC-Shrunk 0.25x Kelly", by_d_all_sh, "kelly", {"f": 0.25}),
        ("Multi-Mkt WC-Shrunk Risk (a=0.7)", by_d_all_sh, "risk_kelly", {"alpha": 0.7, "beta": 0.1}),
        ("Multi-Mkt odds<=6 WC-Shrunk 0.5x", by_d_cap_sh, "kelly", {"f": 0.5}),
        ("Multi-Mkt odds<=6 WC-Shrunk Risk", by_d_cap_sh, "risk_kelly", {"alpha": 0.7, "beta": 0.1}),
    ]
    for name, bdict, kind, kw in configs:
        r = simulate_multimarket(dates_te, bdict, kind, push_whole, half_quarter, rho_dir_tot, **kw)
        rs = resample(r["factors"], runs=1000, keep=0.9, seed=0)
        print(f"  {name:35s}: {r['bets']:4d} bets, final {r['final']:.3f}, "
              f"maxDD {r['drawdown']:5.1%}, boot_med {rs['median']:.3f} [{rs['q05']:.3f}, {rs['q95']:.3f}]")
        sizing_rows.append({"strategy": name, "bets": r["bets"], "final": r["final"],
                            "drawdown": r["drawdown"], "boot_med": rs["median"],
                            "boot_q05": rs["q05"], "boot_q95": rs["q95"]})
        if name == "Multi-Mkt WC-Shrunk Risk (a=0.7)":
            runs_for_plot["Multi-market (risk α=0.7)"] = r
        elif name == "Multi-Mkt WC-Shrunk 0.25x Kelly":
            runs_for_plot["Multi-market (0.25× Kelly)"] = r
        elif name == "1X2 only (WC-shrunk, 0.25x Kelly)":
            runs_for_plot["1X2 only (0.25× Kelly)"] = r

    # Compute calendar indices where each test season starts for panel 2 annotations
    uniq_dates = pd.unique(dates_te)
    date_to_season = {dt: seasons_te[dates_te == dt][0] for dt in uniq_dates}
    season_breaks = []
    seen = set()
    for idx_d, dt in enumerate(uniq_dates):
        s_code = date_to_season[dt]
        if s_code not in seen:
            seen.add(s_code)
            season_breaks.append((idx_d, f"20{s_code[:2]}/{s_code[2:]}"))

    pd.DataFrame(sizing_rows).to_csv(OUT / "multimarket_sizing.csv", index=False)

    # 5. Zero-parameter 3-line benchmark: fixed 60/40 Pinnacle/Avg Power blend + closed-form fractional Kelly
    d_te = df[test].reset_index(drop=True)
    ps1_t = devig_power(np.column_stack([d_te[f"PS{o}"] for o in OUTCOMES]))
    avg1_t = devig_power(np.column_stack([d_te[f"Avg{o}"] for o in OUTCOMES]))
    p1_60 = 0.6 * ps1_t + 0.4 * avg1_t
    pah_60 = 0.6 * devig_2way(d_te["PAHH"], d_te["PAHA"]) + 0.4 * devig_2way(d_te["AvgAHH"], d_te["AvgAHA"])
    pou_60 = 0.6 * devig_2way(d_te["P>2.5"], d_te["P<2.5"]) + 0.4 * devig_2way(d_te["Avg>2.5"], d_te["Avg<2.5"])

    print("\n=== ZERO-PARAMETER 3-LINE BENCHMARK (60/40 POWER BLEND + CLOSED-FORM KELLY, TEST) ===")
    simple_runs = {}
    for f in (0.125, 0.25):
        w, path_s, bets_s, rets_s, dts_s = 1.0, [1.0], 0, [], []
        for dt in pd.unique(dates_te):
            idx = np.flatnonzero(dates_te == dt)
            st_d, rt_d = [], []
            for i in idx:
                best = None
                ev1 = p1_60[i] * o1_te[i] - 1.0
                if ev1.max() > 0.0:
                    c = int(np.argmax(ev1))
                    best = (ev1[c], f * ev1[c] / (o1_te[i, c] - 1.0),
                            float(o1_te[i, c] - 1.0 if r1_te[i] == c else -1.0))
                if ok_ah_te[i] and np.isfinite(pah_60[i]):
                    pa2 = np.array([pah_60[i], 1.0 - pah_60[i]])
                    eva = pa2 * oah_te[i] - 1.0
                    if eva.max() > 0.0 and (best is None or eva.max() > best[0]):
                        c = int(np.argmax(eva))
                        r_ah = float(ah_return(np.array([gd_te[i]]), np.array([lah_te[i]]),
                                               np.array([oah_te[i, c]]), np.array([c]))[0])
                        best = (eva[c], f * eva[c] / (oah_te[i, c] - 1.0), r_ah)
                if best is not None:
                    st_d.append(best[1]); rt_d.append(best[2])
                    rets_s.append(best[2]); dts_s.append(dt)
                if ok_ou_te[i] and np.isfinite(pou_60[i]):
                    po2 = np.array([pou_60[i], 1.0 - pou_60[i]])
                    evo = po2 * oou_te[i] - 1.0
                    if evo.max() > 0.0:
                        c = int(np.argmax(evo))
                        r_ou = float(oou_te[i, c] - 1.0 if you_te[i] == c else -1.0)
                        st_d.append(f * evo[c] / (oou_te[i, c] - 1.0)); rt_d.append(r_ou)
                        rets_s.append(r_ou); dts_s.append(dt)
            if st_d:
                st_arr = np.array(st_d)
                if st_arr.sum() > 0.5:
                    st_arr *= 0.5 / st_arr.sum()
                w *= float(1.0 + np.dot(st_arr, rt_d))
                bets_s += len(st_arr)
            path_s.append(w)
        p_arr = np.array(path_s)
        dd_s = 1.0 - (p_arr / np.maximum.accumulate(p_arr)).min()
        simple_runs[f] = {"path": p_arr, "final": float(w), "drawdown": float(dd_s), "bets": bets_s}
        if f == 0.125:
            rlo, rhi = clustered_bootstrap_ci(np.array(rets_s), np.array(dts_s), n=4000)
            print(f"  Flat stakes: {len(rets_s)} bets, ROI={np.mean(rets_s):+.2%} [{rlo:+.1%}, {rhi:+.1%}]")
        print(f"  Closed-form {f:g}x Kelly (0 params): {bets_s} bets, final {w:.3f}, maxDD {dd_s:.1%}")

    # Plot hero figure comparing Baseline 1X2 vs Fitted 3-Market Risk vs Zero-Param 60/40 Winner (all ~3-8% DD)
    hero_runs = {
        "60/40 3-market (0.125× Kelly)": simple_runs[0.125],
        "Fitted 3-market (risk α=0.7)": runs_for_plot["Multi-market (risk α=0.7)"],
        "Baseline 1X2 only (0.25× Kelly)": runs_for_plot["1X2 only (0.25× Kelly)"],
    }
    plot_multimarket(flat_df.iloc[:4], hero_runs, season_breaks=season_breaks)


if __name__ == "__main__":
    main()
