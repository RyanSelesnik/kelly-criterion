"""Is there an edge, and how much should we bet?

Run with `uv run python -m kelly.backtest`. Writes three figures to outputs/.
"""

import warnings

import numpy as np
import pandas as pd

from kelly.data import OUT, TEST, TRAIN, load, matches
from kelly.evaluate import bootstrap_ci, simulate, value_bets
from kelly.plots import plot_edge, plot_frontier, plot_paths
from kelly.sizing import fractional, kelly, risk_kelly, robust_kelly

warnings.filterwarnings("ignore")


def edge_table(train: dict, test: dict) -> pd.DataFrame:
    rows = []
    for label, m in [("In sample, 2019-22", train), ("Out of sample, 2022-25", test)]:
        v = value_bets(m)
        lo, hi = bootstrap_ci(v["returns"])
        rows.append({"label": label, "bets": len(v["returns"]), "ev": v["ev"].mean(),
                     "clv": v["clv"].mean(), "beat_close": (v["clv"] > 0).mean(),
                     "roi": v["returns"].mean(), "roi_lo": lo, "roi_hi": hi})
    return pd.DataFrame(rows)


def report(name: str, r: dict) -> None:
    print(f"  {name}: {r['bets']} bets, final {r['final']:.3f}, "
          f"drawdown {r['drawdown']:.1%}")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    train, test = matches(load(TRAIN)), matches(load(TEST))

    stats = edge_table(train, test)
    print(stats.round(3).to_string(index=False))
    plot_edge(stats)

    print("\nOut-of-sample sizing")
    frac, rck = [], []
    for f in (0.1, 0.25, 0.5, 1.0):
        r = simulate(test, fractional(kelly, f))
        frac.append((f, r["drawdown"], r["growth"]))
        report(f"{f:g} Kelly", r)
    for alpha in (0.9, 0.8, 0.7, 0.5):
        r = simulate(test, lambda p, R, a=alpha: risk_kelly(p, R, alpha=a, beta=0.1))
        rck.append((alpha, r["drawdown"], r["growth"]))
        report(f"Risk-constrained alpha={alpha}", r)
    eps = 0.02
    robust = simulate(test, lambda p, R: robust_kelly(
        p, R, np.clip(p - eps, 0, 1), np.clip(p + eps, 0, 1)))
    print(f"  Robust Kelly eps={eps}: {robust['bets']} bets")
    plot_frontier(frac, rck)

    plot_paths({
        "Full Kelly": simulate(test, kelly),
        "Risk-constrained": simulate(test, lambda p, R: risk_kelly(p, R, 0.7, 0.1)),
    })


if __name__ == "__main__":
    main()
