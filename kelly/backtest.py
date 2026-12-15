"""Premier League edge analysis and simultaneous matchday sizing.

Run with `uv run python -m kelly.backtest`. Writes three figures to outputs/.
"""

import warnings

import numpy as np
import pandas as pd

from kelly.data import OUT, TEST, TRAIN, load, matches
from kelly.evaluate import (
    clustered_bootstrap_ci, make_day_sizer, simulate_simultaneous, value_bets,
)
from kelly.plots import plot_edge, plot_frontier, plot_paths

warnings.filterwarnings("ignore")


def edge_table(train: dict, test: dict) -> pd.DataFrame:
    rows = []
    for label, m in [("In sample, 2019–22", train), ("Out of sample, 2022–25", test)]:
        v = value_bets(m)
        r_lo, r_hi = clustered_bootstrap_ci(v["returns"], v["dates"])
        c_lo, c_hi = clustered_bootstrap_ci(v["clv"], v["dates"])
        rows.append({"label": label, "bets": len(v["returns"]),
                     "avg_odds": v["odds"].mean(), "ev": v["ev"].mean(),
                     "clv": v["clv"].mean(), "clv_lo": c_lo, "clv_hi": c_hi,
                     "beat_close": (v["clv"] > 0).mean(),
                     "roi": v["returns"].mean(), "roi_lo": r_lo, "roi_hi": r_hi})
    return pd.DataFrame(rows)


def report(name: str, r: dict) -> None:
    print(f"  {name:30s}: {r['bets']:3d} bets, final {r['final']:.3f}, "
          f"drawdown {r['drawdown']:.1%}")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    train, test = matches(load(TRAIN), devig="power"), matches(load(TEST), devig="power")

    stats = edge_table(train, test)
    print("Premier League (Power-devigged Pinnacle vs Bet365)")
    print(stats.round(3).to_string(index=False))
    plot_edge(stats, "edge_in_vs_out_of_sample.png",
              "Premier League: no reliable edge at Power-devigged fair odds",
              "Positive-EV bets at Bet365 (2019–22 in sample vs 2022–25 out of sample), flat stakes")

    print("\nOut-of-sample simultaneous matchday sizing (Premier League)")
    frac, rck = [], []
    for f in (0.1, 0.25, 0.5, 1.0):
        r = simulate_simultaneous(test, make_day_sizer("kelly", f=f))
        frac.append((f, r["drawdown"], r["growth"]))
        report(f"{f:g}x Joint Kelly", r)
    for alpha in (0.9, 0.8, 0.7, 0.5):
        r = simulate_simultaneous(test, make_day_sizer("risk_kelly", alpha=alpha, beta=0.1))
        rck.append((alpha, r["drawdown"], r["growth"]))
        report(f"Risk-constrained alpha={alpha}", r)
    kl = simulate_simultaneous(test, make_day_sizer("kl_robust", delta=0.0005))
    report("KL-robust Kelly delta=0.0005", kl)
    plot_frontier(frac, rck)

    plot_paths({
        "Full Kelly": simulate_simultaneous(test, make_day_sizer("kelly", f=1.0)),
        "Risk-constrained": simulate_simultaneous(test, make_day_sizer("risk_kelly", alpha=0.7, beta=0.1)),
        "Quarter Kelly": simulate_simultaneous(test, make_day_sizer("kelly", f=0.25)),
    }, title="Risk-constrained and quarter Kelly sharply limit drawdown",
       subtitle="Out of sample, Premier League 2022/23 to 2024/25, simultaneous matchday portfolios")


if __name__ == "__main__":
    main()
