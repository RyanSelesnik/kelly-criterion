"""Scale up to 22 European leagues and test our own probability model.

1. Market only: the Premier League rule (Pinnacle probabilities, Bet365
   prices) on every league, to get ten times the bets.
2. Model blend: a walk-forward Poisson goals model per league, pooled with
   the market (see kelly/model.py), with pooling weights fitted in sample.

Bets are scored by closing line value and flat-stake return, in and out of
sample, then sized out of sample with fractional and risk-constrained Kelly.

Run with `uv run python -m kelly.leagues` (several minutes; model predictions
are cached in outputs/model_predictions.parquet).
"""

import warnings

import numpy as np
import pandas as pd

from kelly.data import LEAGUES, OUT, TEST, TRAIN, load, matches
from kelly.evaluate import bootstrap_ci, simulate, value_bets
from kelly.model import apply_decorrelated, decorrelated, fit_pool, pool, predict_league
from kelly.plots import plot_calibration, plot_edge, plot_paths
from kelly.sizing import fractional, kelly, risk_kelly

warnings.filterwarnings("ignore")
WARMUP = ["1819"]
CACHE = OUT / "model_predictions.csv"


def model_probs(df: pd.DataFrame) -> np.ndarray:
    if CACHE.exists():
        c = pd.read_csv(CACHE)
        if len(c) == len(df):
            return c[["H", "D", "A"]].to_numpy()
    out = np.full((len(df), 3), np.nan)
    for lg in df["League"].unique():
        idx = np.flatnonzero(df["League"] == lg)
        out[idx] = predict_league(df.iloc[idx].reset_index(drop=True))
        print(f"  model fitted for {lg}")
    pd.DataFrame(out, columns=["H", "D", "A"]).to_csv(CACHE, index=False)
    return out


def subset(m: dict, mask: np.ndarray) -> dict:
    return {k: v[mask] for k, v in m.items()}


THRESHOLDS = (0.0, 0.02, 0.05, 0.1)
MIN_BETS = 300  # in-sample bets needed before a threshold is trusted


def edge_row(label: str, m: dict, min_ev: float = 0.0) -> dict:
    v = value_bets(m, min_ev)
    lo, hi = bootstrap_ci(v["returns"])
    clo, chi = bootstrap_ci(v["clv"])
    return {"label": label, "min_ev": min_ev, "bets": len(v["returns"]),
            "ev": v["ev"].mean(), "clv": v["clv"].mean(), "clv_lo": clo, "clv_hi": chi,
            "beat_close": (v["clv"] > 0).mean(),
            "roi": v["returns"].mean(), "roi_lo": lo, "roi_hi": hi}


def calibration(p: np.ndarray, result: np.ndarray, bins: int = 10):
    pred = p.ravel()
    hit = (np.arange(3)[None, :] == result[:, None]).ravel()
    edges = np.quantile(pred, np.linspace(0, 1, bins + 1))
    k = np.clip(np.searchsorted(edges, pred, side="right") - 1, 0, bins - 1)
    return (np.array([pred[k == i].mean() for i in range(bins)]),
            np.array([hit[k == i].mean() for i in range(bins)]))


def log_loss(p: np.ndarray, result: np.ndarray) -> float:
    return float(-np.log(p[np.arange(len(result)), result]).mean())


def main() -> None:
    OUT.mkdir(exist_ok=True)
    df = load(WARMUP + TRAIN + TEST, LEAGUES)
    print(f"{len(df)} matches in {df['League'].nunique()} leagues")
    p_model = model_probs(df)

    m = matches(df)
    season = df["Season"].to_numpy()
    train, test = np.isin(season, TRAIN), np.isin(season, TEST)
    w = fit_pool(m["p"][train], p_model[train], m["result"][train])
    print(f"Pooling weights fitted in sample: market {w[0]:.2f}, model {w[1]:.2f}")
    p_blend = pool(m["p"], p_model, w)

    has_model = ~np.isnan(p_model).any(axis=1)
    for name, p in [("market", m["p"]), ("model", p_model), ("blend", p_blend)]:
        print(f"  out-of-sample log loss, {name}: "
              f"{log_loss(p[test & has_model], m['result'][test & has_model]):.4f}")

    blend = {**m, "p": p_blend}
    tr, te, bl_tr, bl_te = subset(m, train), subset(m, test), subset(blend, train), subset(blend, test)

    # 1. Expected-value threshold, chosen in sample by closing line value
    grid = pd.DataFrame([edge_row(f"EV > {t:.0%}", tr, t) for t in THRESHOLDS])
    ok = grid[grid["bets"] >= MIN_BETS]
    t_best = float(ok.loc[ok["clv"].idxmax(), "min_ev"])
    out = pd.DataFrame([edge_row(f"EV > {t:.0%}", te, t) for t in THRESHOLDS])
    print("In sample by threshold\n", grid.round(4).to_string(index=False))
    print("Out of sample by threshold\n", out.round(4).to_string(index=False))
    print(f"Threshold chosen in sample: EV > {t_best:.0%}")
    pd.concat([grid.assign(sample="in"), out.assign(sample="out")]).to_csv(
        OUT / "leagues_thresholds.csv", index=False)

    # 2. Market against model blend, at the chosen threshold
    stats = pd.DataFrame([
        edge_row("Market, in sample", tr, t_best),
        edge_row("Market, out of sample", te, t_best),
        edge_row("Model blend, in sample", bl_tr, t_best),
        edge_row("Model blend, out of sample", bl_te, t_best)])
    print(stats.round(4).to_string(index=False))
    stats.to_csv(OUT / "leagues_edge.csv", index=False)
    plot_edge(stats.iloc[:2], "edge_all_leagues.png",
              "Across 22 leagues, a small edge survives out of sample",
              f"Bets with expected value above {t_best:.0%} at Bet365, flat stakes")

    # Decorrelation loss (Hubacek et al. 2020), gamma swept, model-only bets
    print("\nGoals model recalibrated with the decorrelation loss")
    tr_m, te_m = train & has_model, test & has_model
    for g in (0.0, 0.2, 0.4, 0.6, 0.8):
        wg = decorrelated(p_model[tr_m], m["p"][tr_m], m["result"][tr_m], g)
        t = apply_decorrelated(np.where(has_model[:, None], p_model, m["p"]), wg)
        v = value_bets(subset({**m, "p": t}, te_m))
        corr = np.corrcoef(t[te_m].ravel(), m["p"][te_m].ravel())[0, 1]
        print(f"  gamma={g}: correlation with market {corr:.3f}, "
              f"{len(v['clv'])} bets, closing line value {v['clv'].mean():+.2%}")

    sel = test & has_model
    plot_calibration({"Market": calibration(m["p"][sel], m["result"][sel]),
                      "Goals model": calibration(p_model[sel], m["result"][sel])})

    # 3. Sizing out of sample, market probabilities, chosen threshold
    print("\nOut-of-sample sizing, all leagues")
    runs = {}
    for name, sizer in [("Quarter Kelly", fractional(kelly, 0.25)),
                        ("Half Kelly", fractional(kelly, 0.5)),
                        ("Risk-constrained", lambda p, R: risk_kelly(p, R, 0.7, 0.1))]:
        r = simulate(te, sizer, t_best)
        if name != "Risk-constrained":  # overlaps quarter Kelly on the plot
            runs[name] = r
        print(f"  {name}: {r['bets']} bets, final {r['final']:.3f}, "
              f"drawdown {r['drawdown']:.1%}")
    plot_paths(runs, "bankroll_all_leagues.png",
               "Twenty-two leagues, sized out of sample",
               f"2022/23 to 2024/25, bets with expected value above {t_best:.0%} at Bet365")


if __name__ == "__main__":
    main()
