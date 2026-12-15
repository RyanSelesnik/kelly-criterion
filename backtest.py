"""Backtest Kelly bet sizing on real Premier League odds (football-data.co.uk).

Fair probabilities come from Pinnacle's pre-match odds with the margin removed.
A bet is placed at the best available pre-match price (MaxH/MaxD/MaxA, same
snapshot as the Pinnacle odds) when its expected value exceeds a threshold.
Stake is a fraction of the Kelly bet. No closing odds are used, so there is no
look-ahead.

The edge threshold is chosen on 2019/20 to 2021/22 and then tested on
2022/23 to 2024/25.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RAW = Path(__file__).parent / "data" / "raw"
OUT = Path(__file__).parent / "outputs"
TRAIN = ["1920", "2021", "2122"]
TEST = ["2223", "2324", "2425"]
OUTCOMES = ["H", "D", "A"]


def load(seasons: list[str]) -> pd.DataFrame:
    frames = []
    for s in seasons:
        df = pd.read_csv(RAW / f"E0_{s}.csv", encoding="latin-1").copy()
        df = df.assign(Season=s)
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)
    cols = [f"PS{o}" for o in OUTCOMES] + [f"Max{o}" for o in OUTCOMES]
    df = df.dropna(subset=cols + ["FTR"]).sort_values(["Date", "Time"])
    return df.reset_index(drop=True)


def candidate_bets(df: pd.DataFrame) -> pd.DataFrame:
    """One candidate per match: the outcome with the highest expected value."""
    inv = np.column_stack([1 / df[f"PS{o}"] for o in OUTCOMES])
    fair = inv / inv.sum(axis=1, keepdims=True)  # remove Pinnacle's margin
    best = np.column_stack([df[f"Max{o}"] for o in OUTCOMES])
    ev = fair * best - 1
    k = ev.argmax(axis=1)
    rows = np.arange(len(df))
    return pd.DataFrame({
        "Date": df["Date"],
        "Season": df["Season"],
        "p": fair[rows, k],
        "odds": best[rows, k],
        "ev": ev[rows, k],
        "won": df["FTR"].to_numpy() == np.array(OUTCOMES)[k],
    })


def simulate(bets: pd.DataFrame, threshold: float, kelly_frac: float,
             cap: float = 0.05) -> dict:
    """Bet sequentially; stake = kelly_frac * Kelly fraction, capped."""
    sel = bets[bets["ev"] > threshold]
    wealth, path, staked, profit = 1.0, [1.0], 0.0, 0.0
    for p, o, won in zip(sel["p"], sel["odds"], sel["won"]):
        f_star = (p * o - 1) / (o - 1)  # full Kelly fraction
        stake = min(kelly_frac * f_star, cap) * wealth
        gain = stake * (o - 1) if won else -stake
        wealth += gain
        staked += stake
        profit += gain
        path.append(wealth)
    path = np.array(path)
    drawdown = 1 - (path / np.maximum.accumulate(path)).min()
    return {
        "bets": len(sel),
        "final": wealth,
        "roi": profit / staked if staked else 0.0,
        "max_drawdown": drawdown,
        "path": path,
    }


INK = "#333333"
MUTED = "#8a8a8a"
SERIES = ["#257de0", "#f47230", "#00b894"]  # validated categorical slots 1-3


def tufte(ax) -> None:
    """Strip non-data ink: no box, light ticks, no grid."""
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(MUTED)
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(colors=MUTED, labelcolor=INK, width=0.6, labelsize=9)
    ax.spines["left"].set_position(("outward", 6))
    ax.spines["bottom"].set_position(("outward", 6))


def plot_paths(test: pd.DataFrame, threshold: float) -> list[dict]:
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    tufte(ax)
    ax.axhline(1.0, color=MUTED, lw=0.6, ls=(0, (2, 3)))
    results = []
    for (frac, label), color in zip(
        [(1.0, "Full Kelly"), (0.5, "Half Kelly"), (0.25, "Quarter Kelly")], SERIES
    ):
        r = simulate(test, threshold, frac)
        results.append({"label": label, **r})
        ax.plot(r["path"], color=color, lw=1.6)
        ax.annotate(
            f"{label}  {r['final']:.2f}",
            xy=(len(r["path"]) - 1, r["path"][-1]), xytext=(6, 0),
            textcoords="offset points", va="center", fontsize=9, color=INK,
        )
    ax.set_xlim(0, len(results[0]["path"]) + 90)
    ax.set_xlabel("Bet number", color=INK, fontsize=9)
    ax.set_ylabel("Bankroll (start = 1)", color=INK, fontsize=9)
    fig.text(0.015, 0.95, "Out of sample, the edge disappears: smaller stakes lose less",
             fontsize=11, color=INK)
    fig.text(0.015, 0.905, f"Premier League 2022/23 to 2024/25, {results[0]['bets']} bets "
             f"at a {threshold:.0%} edge threshold", fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(OUT / "bankroll_out_of_sample.png", facecolor="white")
    plt.close(fig)
    return results


def plot_thresholds(train: pd.DataFrame, test: pd.DataFrame,
                    thresholds: list[float]) -> pd.DataFrame:
    rows = []
    for t in thresholds:
        rows.append({"threshold": t,
                     "train": simulate(train, t, 0.25)["roi"],
                     "test": simulate(test, t, 0.25)["roi"]})
    table = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    tufte(ax)
    ax.axhline(0, color=MUTED, lw=0.6)
    x = table["threshold"] * 100
    for col, label, color in [("train", "In sample, 2019/20 to 2021/22", SERIES[0]),
                              ("test", "Out of sample, 2022/23 to 2024/25", SERIES[1])]:
        y = table[col] * 100
        ax.plot(x, y, color=color, lw=1.6, marker="o", ms=5,
                markeredgecolor="white", markeredgewidth=1.2)
        ax.annotate(label, xy=(x.iloc[-1], y.iloc[-1]), xytext=(8, 0),
                    textcoords="offset points", va="center", fontsize=9, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{v:g}%" for v in x])
    ax.set_xlim(x.min() - 0.2, x.max() + 2.8)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: "0%" if round(v) == 0 else f"{v:+.0f}%"))
    ax.set_xlabel("Minimum expected value to place a bet", color=INK, fontsize=9)
    ax.set_ylabel("Return on stake", color=INK, fontsize=9)
    fig.text(0.015, 0.95, "The in-sample edge does not survive out of sample",
             fontsize=11, color=INK)
    fig.text(0.015, 0.905, "Return on stake by edge threshold, quarter Kelly",
             fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(OUT / "roi_by_threshold.png", facecolor="white")
    plt.close(fig)
    return table


def main() -> None:
    OUT.mkdir(exist_ok=True)
    train = candidate_bets(load(TRAIN))
    test = candidate_bets(load(TEST))
    thresholds = [0.0, 0.01, 0.02, 0.03, 0.05]

    print("Train (2019/20-2021/22): choose edge threshold, quarter Kelly")
    best_t, best_final = None, -np.inf
    for t in thresholds:
        r = simulate(train, t, 0.25)
        print(f"  threshold {t:.2f}: {r['bets']:4d} bets, final {r['final']:.3f}, "
              f"ROI {r['roi']:+.2%}, max drawdown {r['max_drawdown']:.1%}")
        if r["final"] > best_final:
            best_t, best_final = t, r["final"]

    print(f"\nTest (2022/23-2024/25) at threshold {best_t:.2f}")
    for r in plot_paths(test, best_t):
        print(f"  {r['label']:13s}: {r['bets']:4d} bets, final {r['final']:.3f}, "
              f"ROI {r['roi']:+.2%}, max drawdown {r['max_drawdown']:.1%}")
    print("\nROI by threshold, quarter Kelly")
    print(plot_thresholds(train, test, thresholds).to_string(index=False))


if __name__ == "__main__":
    main()
