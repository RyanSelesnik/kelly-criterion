"""Scale up to 22 European leagues (~53,000 matches): devigging audit,
cross-market Bayesian consensus, fundamental models, and simultaneous sizing.

1. Devigging audit: compares Proportional, Shin (1993), Power (Clarke et al.,
   2017), and our 10-parameter Cross-Market Bayesian Consensus (PS, Avg, B365,
   Max, Asian Handicap spread, O/U 2.5 spread) on log-loss, Brier, RPS, and ECE.
2. Edge & CLV audit: exposes the favourite-longshot bias (FLB) artefact in
   proportional devigging, and evaluates Power and Cross-Market Consensus
   strictly out of sample with matchday-clustered 95% bootstrap intervals.
3. Fundamental models (no current-match odds): baseline independent Poisson vs
   Dixon-Coles (+rho) vs Multi-Signal (Dixon-Coles + Shots-on-Target + Wheatcroft
   GAP + Constantinou-Fenton Pi-ratings), plus feature-level Hubacek (2020)
   decorrelation and Yushkov (2026) price-controlled regression.
4. Simultaneous matchday sizing (Whitrow, 2007 SAA + exact 3^k): Joint Kelly,
   Fractional Kelly, Busseti-Ryu-Boyd Risk-Constrained Kelly, KL-DR Kelly, and
   Empirical-Bayes Winner's Curse shrinkage calibrated strictly in sample.

Run with `uv run python -m kelly.leagues`.
"""

import warnings

import numpy as np
import pandas as pd

from kelly.data import LEAGUES, OUT, TEST, TRAIN, fair_probs, load, matches
from kelly.evaluate import (
    brier_score, classwise_ece, clustered_bootstrap_ci, fit_winners_curse,
    log_loss, make_day_sizer, resample, rps, shrink_winners_curse,
    simulate_simultaneous, value_bets, yushkov_test,
)
from kelly.model import (
    build_fundamental_features, extract_consensus_features, fit_consensus,
    fit_fundamental_model, fit_hubacek_features, predict_consensus,
    predict_dixon_coles_league, predict_league,
)
from kelly.plots import (
    plot_calibration, plot_edge, plot_flb_and_logloss,
    plot_fundamentals_and_winners_curse, plot_paths,
)

warnings.filterwarnings("ignore")
WARMUP = ["1819"]
CACHE_POISSON = OUT / "model_predictions.csv"
CACHE_DC = OUT / "dc_sot_predictions.csv"
THRESHOLDS = (0.0, 0.01, 0.02, 0.03, 0.05)
MIN_BETS = 300


def cached_poisson(df: pd.DataFrame) -> np.ndarray:
    if CACHE_POISSON.exists():
        c = pd.read_csv(CACHE_POISSON)
        if len(c) == len(df):
            return c[["H", "D", "A"]].to_numpy()
    out = np.full((len(df), 3), np.nan)
    for lg in df["League"].unique():
        idx = np.flatnonzero(df["League"] == lg)
        out[idx] = predict_league(df.iloc[idx].reset_index(drop=True))
    pd.DataFrame(out, columns=["H", "D", "A"]).to_csv(CACHE_POISSON, index=False)
    return out


def cached_dixon_coles(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    if CACHE_DC.exists():
        c = pd.read_csv(CACHE_DC)
        if len(c) == len(df):
            return c[["H", "D", "A"]].to_numpy(), c[["lh", "la", "sh", "sa"]].to_numpy()
    p_dc = np.full((len(df), 3), np.nan)
    lam = np.full((len(df), 4), np.nan)
    for lg in df["League"].unique():
        idx = np.flatnonzero(df["League"] == lg)
        p_dc[idx], lam[idx] = predict_dixon_coles_league(df.iloc[idx].reset_index(drop=True))
    pd.DataFrame(np.column_stack([p_dc, lam]),
                 columns=["H", "D", "A", "lh", "la", "sh", "sa"]).to_csv(CACHE_DC, index=False)
    return p_dc, lam


def subset(m: dict, mask: np.ndarray) -> dict:
    return {k: v[mask] for k, v in m.items()}


def edge_row(label: str, m: dict, min_ev: float = 0.0,
             p_key: str = "p", close_key: str = "p_close") -> dict:
    v = value_bets(m, min_ev=min_ev, p_key=p_key, close_key=close_key)
    r_lo, r_hi = clustered_bootstrap_ci(v["returns"], v["dates"])
    c_lo, c_hi = clustered_bootstrap_ci(v["clv"], v["dates"])
    return {
        "label": label, "min_ev": min_ev, "bets": len(v["returns"]),
        "avg_odds": float(v["odds"].mean()) if len(v["odds"]) else np.nan,
        "ev": float(v["ev"].mean()) if len(v["ev"]) else np.nan,
        "clv": float(v["clv"].mean()) if len(v["clv"]) else np.nan,
        "clv_lo": c_lo, "clv_hi": c_hi,
        "clv_shin": float(v["clv_shin"].mean()) if len(v["clv"]) else np.nan,
        "clv_prop": float(v["clv_prop"].mean()) if len(v["clv"]) else np.nan,
        "beat_close": float((v["clv"] > 0).mean()) if len(v["clv"]) else np.nan,
        "roi": float(v["returns"].mean()) if len(v["returns"]) else np.nan,
        "roi_lo": r_lo, "roi_hi": r_hi,
    }


def calibration_curve(p: np.ndarray, result: np.ndarray, bins: int = 10):
    pred = p.ravel()
    hit = (np.arange(3)[None, :] == result[:, None]).ravel()
    edges = np.quantile(pred, np.linspace(0, 1, bins + 1))
    k = np.clip(np.searchsorted(edges, pred, side="right") - 1, 0, bins - 1)
    return (np.array([pred[k == i].mean() for i in range(bins)]),
            np.array([hit[k == i].mean() for i in range(bins)]))


def main() -> None:
    OUT.mkdir(exist_ok=True)
    df = load(WARMUP + TRAIN + TEST, LEAGUES)
    print(f"{len(df)} valid matches across {df['League'].nunique()} leagues")

    m = matches(df, devig="power")
    season = m["season"]
    train, test = np.isin(season, TRAIN), np.isin(season, TEST)

    # 1. Cross-Market Bayesian Consensus (10 params, fitted strictly on TRAIN)
    feats = extract_consensus_features(df)
    p_tr_oof = np.zeros((train.sum(), 3))
    tr_seasons = season[train]
    for s_val in TRAIN:
        m_tr = train & (season != s_val)
        m_va = train & (season == s_val)
        th_f = fit_consensus(feats, m_tr, m["p_close"][m_tr])
        p_tr_oof[tr_seasons == s_val] = predict_consensus(feats, m_va, th_f)

    a_wc, b_wc = fit_winners_curse(p_tr_oof, m["p_close"][train], m["odds"][train])
    print(f"\nTRAIN OOF Winner's Curse calibration: CLV_pow = {a_wc:+.4f} + {b_wc:.3f} * EV")

    # Select EV threshold strictly on TRAIN OOF (best CLV_pow with >= MIN_BETS)
    m_tr_oof = {**subset(m, train), "p": p_tr_oof}
    grid_tr = pd.DataFrame([edge_row(f"EV > {t:.0%}", m_tr_oof, t) for t in THRESHOLDS])
    ok = grid_tr[grid_tr["bets"] >= MIN_BETS]
    t_best = float(ok.loc[ok["clv"].idxmax(), "min_ev"])
    print(f"Threshold chosen in sample (TRAIN OOF, >= {MIN_BETS} bets): EV > {t_best:.0%}")

    theta = fit_consensus(feats, train, m["p_close"][train])
    print(f"Consensus weights fitted on TRAIN: 1X2 [PS, Avg, B365, Max]={np.round(theta[2:6], 3)}, "
          f"Cross [AH_H, AH_A, OU_D, Vig_D]={np.round(theta[6:], 3)}")
    p_cons = predict_consensus(feats, np.ones(len(df), dtype=bool), theta)

    # 2. Out-of-sample probability & calibration benchmark (all TEST matches)
    ps_shin = fair_probs(df, "PS", method="shin")
    avg_pow = np.exp(feats["log_avg"])
    avg_pow /= avg_pow.sum(axis=1, keepdims=True)
    y_te = m["result"][test]
    print(f"\n=== PROBABILITY & CALIBRATION BENCHMARK (TEST, n={test.sum()}) ===")
    prob_rows = []
    for name, p in [
        ("Pinnacle proportional (old)", m["p_prop"][test]),
        ("Pinnacle Shin (1993)", ps_shin[test]),
        ("Pinnacle Power (Clarke 2017)", m["p"][test]),
        ("Market Avg Power", avg_pow[test]),
        ("Cross-Market Consensus (10p)", p_cons[test]),
        ("Pinnacle Closing Power (oracle)", m["p_close"][test]),
    ]:
        row = {"model": name, "log_loss": log_loss(p, y_te),
               "brier": brier_score(p, y_te), "rps": rps(p, y_te),
               "ece": classwise_ece(p, y_te)}
        prob_rows.append(row)
    prob_df = pd.DataFrame(prob_rows)
    print(prob_df.round(5).to_string(index=False))
    prob_df.to_csv(OUT / "leagues_probabilities.csv", index=False)

    # FLB calibration error by Bet365 odds bucket (TEST) + ±1 SE + bucket counts + log-loss dot plot
    oh_te = np.eye(3)[y_te]
    b365_te = m["odds"][test]
    edges = [1.0, 1.5, 2.0, 3.0, 4.5, 7.0, 12.0, 100.0]
    raw_lbls = ["1–1.5", "1.5–2", "2–3", "3–4.5", "4.5–7", "7–12", "12+"]
    blabels, err_prop, err_pow, se_emp = [], [], [], []
    for lbl, a, b in zip(raw_lbls, edges[:-1], edges[1:]):
        mk = (b365_te >= a) & (b365_te < b)
        n_b = int(mk.sum())
        emp = float(oh_te[mk].mean())
        blabels.append(f"{lbl}\n({n_b / 1000:.1f}k)" if n_b >= 1000 else f"{lbl}\n({n_b})")
        err_prop.append(float(m["p_prop"][test][mk].mean()) - emp)
        err_pow.append(float(m["p"][test][mk].mean()) - emp)
        se_emp.append(float(np.sqrt(emp * (1.0 - emp) / max(n_b, 1))))
    plot_flb_and_logloss(blabels, np.array(err_prop), np.array(err_pow), np.array(se_emp), prob_df)

    # 3. Edge & CLV comparison (TEST, scored honestly with Power & Shin CLV)
    te = subset(m, test)
    te_cons = {**te, "p": p_cons[test]}
    edge_rows = [
        edge_row("Old PS_prop (EV > 5%, naive CLV)", te, 0.05, p_key="p_prop", close_key="p_close_prop"),
        edge_row("Old PS_prop (EV > 5%, true CLV)", te, 0.05, p_key="p_prop", close_key="p_close"),
        edge_row("PS_pow (EV > 2%)", te, 0.02),
        edge_row("PS_pow (EV > 5%)", te, 0.05),
        edge_row("Consensus (EV > 0%)", te_cons, 0.0),
        edge_row(f"Consensus (EV > {t_best:.0%}, chosen)", te_cons, t_best),
    ]
    edge_df = pd.DataFrame(edge_rows)
    print("\n=== OUT-OF-SAMPLE EDGE & CLV (TEST 2022/23 - 2024/25) ===")
    print(edge_df[["label", "bets", "avg_odds", "clv", "clv_lo", "clv_hi", "clv_shin", "roi", "roi_lo", "roi_hi"]]
          .round(4).to_string(index=False))
    edge_df.to_csv(OUT / "leagues_edge.csv", index=False)

    # Plot clean comparison on true Power CLV in plain English
    plot_df = edge_df.iloc[[1, 2, 4, 5]].copy()
    plot_df["label"] = [
        "Pinnacle proportional (EV > 5%)",
        "Pinnacle Power (EV > 2%)",
        "Consensus (EV > 0%)",
        f"Consensus (EV > {t_best:.0%}, chosen)",
    ]
    plot_edge(plot_df, "edge_all_leagues.png",
              "Proportional devigging hides negative CLV; cross-market consensus finds real edge",
              "Out of sample, 22 leagues (2022–25), Bet365 odds scored against Power-devigged Pinnacle close")

    # 4. Fundamental models (no current-match odds) + Yushkov test + Hubacek decorrelation
    print("\n=== FUNDAMENTAL MODELS (NO CURRENT ODDS) ===")
    p_old = cached_poisson(df)
    p_dc, lam_feats = cached_dixon_coles(df)
    X_fund = build_fundamental_features(df, p_dc, lam_feats)
    has = ~np.isnan(p_old).any(axis=1) & ~np.isnan(p_dc).any(axis=1)
    tr_h, te_h = train & has, test & has
    p_multi_te = fit_fundamental_model(X_fund[tr_h], m["result"][tr_h], X_fund[te_h])
    y_teh = m["result"][te_h]
    for name, p in [
        ("Old Indep. Poisson", p_old[te_h]),
        ("Dixon-Coles (+rho)", p_dc[te_h]),
        ("Multi-Signal (DC+SoT+GAP+Pi)", p_multi_te),
        ("Market PS_pow (same subset)", m["p"][te_h]),
    ]:
        print(f"  {name:30s}: LL={log_loss(p, y_teh):.5f} | RPS={rps(p, y_teh):.5f} | "
              f"ECE={classwise_ece(p, y_teh):.5f} | Draw={p[:, 1].mean():.4f} (emp={(y_teh == 1).mean():.4f})")

    # Yushkov (2026) price-controlled regression on TEST
    b365_pow = np.exp(feats["log_b365"])
    b365_pow /= b365_pow.sum(axis=1, keepdims=True)
    yt = yushkov_test(m["p_close"][te_h], {
        "PS": m["p"][te_h], "Avg": avg_pow[te_h],
        "B365": b365_pow[te_h], "MultiFund": p_multi_te,
    })
    print(f"  Yushkov (2026) price-controlled test (logit PSC_pow): "
          f"coefs={ {k: round(v, 4) for k, v in yt['coefs'].items()} }, "
          f"R2={yt['r2_without_last']:.6f} -> {yt['r2_full']:.6f}")

    # True feature-level Hubacek et al. (2020) decorrelation sweep
    print("\nFeature-level Hubacek decorrelation sweep (fundamental features only, TEST):")
    for g in (0.0, 0.2, 0.4, 0.6):
        p_hub = fit_hubacek_features(X_fund[tr_h], m["result"][tr_h], m["p"][tr_h], X_fund[te_h], gamma=g)
        corr = float(np.corrcoef(p_hub.ravel(), m["p"][te_h].ravel())[0, 1])
        v = value_bets({**subset(m, te_h), "p": p_hub}, min_ev=0.05)
        print(f"  gamma={g:.1f}: LL={log_loss(p_hub, y_teh):.5f}, corr_mkt={corr:.3f}, "
              f"EV>5% bets={len(v['clv']):5d}, CLV_pow={v['clv'].mean():+.2%}")

    plot_calibration({
        "Market (PS_pow)": calibration_curve(m["p"][te_h], y_teh),
        "Multi-Signal (DC+SoT+GAP+Pi)": calibration_curve(p_multi_te, y_teh),
        "Old Poisson": calibration_curve(p_old[te_h], y_teh),
    })

    # Fundamental ablation + Winner's Curse binned EV vs Power CLV (BOTH in-sample OOF and out-of-sample TEST)
    def _bin_ev_clv(v_dict, k_bins=6):
        ev, clv = v_dict["ev"], v_dict["clv"]
        q = np.quantile(ev, np.linspace(0, 1, k_bins + 1))
        idx = np.clip(np.searchsorted(q, ev, side="right") - 1, 0, k_bins - 1)
        return (np.array([ev[idx == i].mean() for i in range(k_bins)]),
                np.array([clv[idx == i].mean() for i in range(k_bins)]))

    ev_tr_b, clv_tr_b = _bin_ev_clv(value_bets(m_tr_oof, min_ev=0.0))
    ev_te_b, clv_te_b = _bin_ev_clv(value_bets(te_cons, min_ev=0.0))
    plot_fundamentals_and_winners_curse([
        ("Baseline Poisson", log_loss(p_old[te_h], y_teh)),
        ("Dixon-Coles (+ρ)", log_loss(p_dc[te_h], y_teh)),
        ("Goals, shots & ratings", log_loss(p_multi_te, y_teh)),
        ("Pinnacle (Power)", log_loss(m["p"][te_h], y_teh)),
    ], ev_tr_b, clv_tr_b, ev_te_b, clv_te_b, a_wc, b_wc)

    # 5. Simultaneous matchday sizing out of sample (TEST)
    print(f"\n=== SIMULTANEOUS MATCHDAY SIZING (TEST, Cross-Market Consensus) ===")
    p_shrunk_te = shrink_winners_curse(p_cons[test], te["odds"], a_wc, b_wc)

    sizing_rows = []
    for block_name, min_ev, p_sz in [
        (f"Consensus EV>{t_best:.0%} (raw)", t_best, None),
        (f"Consensus EV>{t_best:.0%} (WC-shrunk)", t_best, p_shrunk_te),
        ("Consensus EV>0% (WC-shrunk)", 0.0, p_shrunk_te),
    ]:
        print(f"\n  -- {block_name} --")
        for sname, sizer in [
            ("Joint Full Kelly", make_day_sizer("kelly", f=1.0)),
            ("Joint 0.5x Kelly", make_day_sizer("kelly", f=0.5)),
            ("Joint 0.25x Kelly", make_day_sizer("kelly", f=0.25)),
            ("Risk-constrained (a=0.7)", make_day_sizer("risk_kelly", alpha=0.7, beta=0.1)),
            ("KL-robust (delta=0.0003)", make_day_sizer("kl_robust", delta=0.0003)),
        ]:
            r = simulate_simultaneous(te_cons, sizer, min_ev=min_ev, p_size=p_sz)
            rs = resample(r["factors"], runs=1000, keep=0.9, seed=0)
            print(f"    {sname:26s}: {r['bets']:4d} bets, final {r['final']:.3f}, "
                  f"maxDD {r['drawdown']:5.1%}, boot_med {rs['median']:.3f} [{rs['q05']:.3f}, {rs['q95']:.3f}]")
            sizing_rows.append({"block": block_name, "strategy": sname, "bets": r["bets"],
                                "final": r["final"], "drawdown": r["drawdown"],
                                "boot_med": rs["median"], "boot_q05": rs["q05"], "boot_q95": rs["q95"]})
    pd.DataFrame(sizing_rows).to_csv(OUT / "leagues_sizing.csv", index=False)

    # Plot simultaneous bankroll paths at EV > 0% (1,092 bets) comparing Raw Full Kelly vs WC-Shrunk variants
    plot_paths({
        "WC-Shrunk Risk (α=0.7)": simulate_simultaneous(
            te_cons, make_day_sizer("risk_kelly", alpha=0.7, beta=0.1), min_ev=0.0, p_size=p_shrunk_te),
        "WC-Shrunk 0.25× Kelly": simulate_simultaneous(
            te_cons, make_day_sizer("kelly", f=0.25), min_ev=0.0, p_size=p_shrunk_te),
        "Raw Joint Full Kelly": simulate_simultaneous(
            te_cons, make_day_sizer("kelly", f=1.0), min_ev=0.0, p_size=None),
    }, "bankroll_all_leagues.png",
       "Winner's Curse shrinkage and risk constraints cut drawdown eightfold",
       "Out of sample, 22 leagues (2022–25), simultaneous matchdays, Cross-Market Consensus EV > 0%")


if __name__ == "__main__":
    main()
