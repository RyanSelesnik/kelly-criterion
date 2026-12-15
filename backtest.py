"""Backtest Kelly bet sizing on real Premier League odds (football-data.co.uk).

Strategy
- Fair probabilities: Pinnacle's pre-match odds with the margin removed.
- Bet at Bet365's pre-match odds (same snapshot) on any outcome whose expected
  value is positive. One bookmaker, so every price could really be taken.
- Size the bets on home, draw, and away jointly (plus cash) with:
  fractional Kelly, risk-constrained Kelly (Busseti, Ryu, Boyd 2016), and
  distributionally robust Kelly (Sun and Boyd). See kelly_boyd.py.

Evaluation
- In sample 2019/20 to 2021/22, out of sample 2022/23 to 2024/25. Nothing is
  tuned on the out-of-sample seasons.
- Pinnacle's closing odds are used only to score bets (closing line value).
"""

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from kelly_boyd import kelly, risk_kelly, robust_kelly

warnings.filterwarnings("ignore", message=".*DPP.*")

RAW = Path(__file__).parent / "data" / "raw"
OUT = Path(__file__).parent / "outputs"
TRAIN = ["1920", "2021", "2122"]
TEST = ["2223", "2324", "2425"]
OUTCOMES = ["H", "D", "A"]

INK, MUTED = "#333333", "#8a8a8a"
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Palatino", "Charter", "Georgia", "DejaVu Serif"],
    "mathtext.fontset": "stix",
})
SERIES = ["#257de0", "#f47230", "#00b894"]  # validated categorical slots 1-3


def load(seasons: list[str]) -> pd.DataFrame:
    frames = [pd.read_csv(RAW / f"E0_{s}.csv", encoding="latin-1").assign(Season=s)
              for s in seasons]
    df = pd.concat(frames, ignore_index=True)
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)
    cols = [f"{b}{o}" for b in ("PS", "PSC", "B365") for o in OUTCOMES] + ["FTR"]
    return df.dropna(subset=cols).sort_values(["Date", "Time"]).reset_index(drop=True)


def arrays(df: pd.DataFrame) -> dict:
    def fair(prefix: str) -> np.ndarray:
        inv = np.column_stack([1 / df[f"{prefix}{o}"] for o in OUTCOMES])
        return inv / inv.sum(axis=1, keepdims=True)
    return {
        "p": fair("PS"),            # decision probabilities
        "p_close": fair("PSC"),     # evaluation only
        "odds": np.column_stack([df[f"B365{o}"] for o in OUTCOMES]),
        "result": df["FTR"].map({"H": 0, "D": 1, "A": 2}).to_numpy(),
        "season": df["Season"].to_numpy(),
    }


def bootstrap_ci(x: np.ndarray, n: int = 10_000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def value_bets(a: dict) -> dict:
    """Every positive-EV outcome, scored at flat stakes."""
    mask = a["p"] * a["odds"] > 1
    rows, cols = np.nonzero(mask)
    odds = a["odds"][rows, cols]
    return {
        "returns": np.where(a["result"][rows] == cols, odds - 1, -1.0),
        "clv": a["p_close"][rows, cols] * odds - 1,
        "ev": a["p"][rows, cols] * odds - 1,
    }


def simulate(a: dict, sizer) -> dict:
    """Bet match by match; sizer(p, odds) returns (home, draw, away, cash)."""
    wealth, path, bets = 1.0, [1.0], 0
    for p, odds, r in zip(a["p"], a["odds"], a["result"]):
        if np.any(p * odds > 1):
            b = sizer(p, odds)
            if b[:3].sum() > 0:
                bets += 1
                wealth *= odds[r] * b[r] + b[3]
        path.append(wealth)
    path = np.array(path)
    return {"path": path, "bets": bets, "final": wealth,
            "growth": np.log(wealth) / (len(path) - 1),
            "drawdown": 1 - (path / np.maximum.accumulate(path)).min()}


def fractional(f: float):
    def sizer(p, odds):
        b = kelly(p, odds)
        return np.r_[f * b[:3], 1 - f * b[:3].sum()]
    return sizer


def tufte(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
        ax.spines[side].set_linewidth(0.6)
        ax.spines[side].set_position(("outward", 6))
    ax.tick_params(colors=MUTED, labelcolor=INK, width=0.6, labelsize=9)


def range_frame(ax, x, y) -> None:
    """Tufte range frame: each axis line spans only the data."""
    ax.spines["bottom"].set_bounds(np.min(x), np.max(x))
    ax.spines["left"].set_bounds(np.min(y), np.max(y))


def titles(fig, title: str, subtitle: str) -> None:
    fig.text(0.015, 0.95, title, fontsize=11, color=INK)
    fig.text(0.015, 0.905, subtitle, fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.88))


def pct(v, _=None, signed=True) -> str:
    return "0%" if round(v, 1) == 0 else (f"{v:+.0f}%" if signed else f"{v:.0f}%")


def plot_paths(runs: dict[str, dict], seasons: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    tufte(ax)
    ax.axhline(1.0, color=MUTED, lw=0.6, ls=(0, (2, 3)))
    # season dividers, labelled along the top
    starts = np.r_[0, np.flatnonzero(seasons[1:] != seasons[:-1]) + 1]
    top = max(r["path"].max() for r in runs.values())
    for k, i in enumerate(starts):
        if i > 0:
            ax.axvline(i, color=MUTED, lw=0.4, alpha=0.6)
        s = seasons[i]
        ax.text(i + 12, top * 1.005, f"20{s[:2]}/{s[2:]}", fontsize=8, color=MUTED,
                va="bottom")
    # mark full Kelly's worst drawdown
    full = next(iter(runs.values()))["path"]
    peak_run = np.maximum.accumulate(full)
    trough = int(np.argmin(full / peak_run))
    peak = peak_run[trough]
    ax.vlines(trough + 8, full[trough], peak, color=INK, lw=0.6)
    ax.hlines([full[trough], peak], trough + 4, trough + 12, color=INK, lw=0.6)
    ax.text(trough + 18, (peak + full[trough]) / 2,
            f"worst drawdown\n{1 - full[trough] / peak:.0%}", fontsize=8, color=INK,
            va="center")
    for (label, r), color in zip(runs.items(), SERIES):
        ax.plot(r["path"], color=color, lw=1.6)
        ax.annotate(f"{label}  {r['final']:.3f}", xy=(len(r["path"]) - 1, r["path"][-1]),
                    xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=9, color=INK)
    n = len(next(iter(runs.values()))["path"])
    ax.set_xlim(0, n * 1.22)
    ax.xaxis.set_major_locator(plt.MultipleLocator(200))
    lows = min(r["path"].min() for r in runs.values())
    range_frame(ax, [0, n - 1], [lows, top])
    ax.set_xlabel("Match number", color=INK, fontsize=9)
    ax.set_ylabel("Bankroll (start = 1)", color=INK, fontsize=9)
    titles(fig, "Risk-constrained Kelly gives up some growth for a much smaller drawdown",
           "Out of sample, Premier League 2022/23 to 2024/25, bets at Bet365 odds")
    fig.savefig(OUT / "bankroll_out_of_sample.png", facecolor="white")
    plt.close(fig)


def plot_frontier(frac: list[tuple], rck: list[tuple]) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    tufte(ax)
    for pts, label, color, fmt, dy in [(frac, "Fractional Kelly", SERIES[0], "{:g}× Kelly", 8),
                                       (rck, "Risk-constrained Kelly", SERIES[1], "α = {:g}", -13)]:
        x = [d * 100 for _, d, _ in pts]
        y = [g * 1000 for _, _, g in pts]
        ax.plot(x, y, color=color, lw=1.6, marker="o", ms=5,
                markeredgecolor="white", markeredgewidth=1.2)
        for (param, d, g) in pts:
            ax.annotate(fmt.format(param), xy=(d * 100, g * 1000), xytext=(-4 if dy > 0 else 4, dy),
                        textcoords="offset points", ha="right" if dy > 0 else "left",
                        fontsize=8, color=MUTED)
        ax.annotate(label, xy=(x[-1], y[-1]), xytext=(8, -2),
                    textcoords="offset points", va="center", fontsize=9, color=INK)
    ax.set_xlim(left=0, right=max(d for _, d, _ in frac) * 100 * 1.3)
    allx = [d * 100 for _, d, _ in frac + rck]
    ally = [g * 1000 for _, _, g in frac + rck]
    range_frame(ax, allx, [0, max(ally)])
    ax.set_ylim(bottom=0)
    ax.xaxis.set_major_locator(plt.MultipleLocator(2))
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: pct(v, signed=False)))
    ax.set_xlabel("Worst drawdown", color=INK, fontsize=9)
    ax.set_ylabel("Log growth per 1,000 matches", color=INK, fontsize=9)
    titles(fig, "Both methods trace the same growth-drawdown trade-off",
           "Out of sample, 2022/23 to 2024/25; up and to the left is better")
    fig.savefig(OUT / "growth_vs_drawdown.png", facecolor="white")
    plt.close(fig)


def plot_edge(stats: pd.DataFrame) -> None:
    y = np.arange(len(stats))[::-1]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8, 3.3), dpi=150, sharey=True,
                                 gridspec_kw={"wspace": 0.12})
    panels = [(a1, "clv", None, None, "Closing line value", SERIES[0]),
              (a2, "roi", "roi_lo", "roi_hi", "Return on stake (95% bootstrap interval)",
               SERIES[1])]
    for ax, col, lo, hi, xlabel, color in panels:
        tufte(ax)
        ax.axvline(0, color=MUTED, lw=0.6)
        if lo:
            ax.hlines(y, stats[lo] * 100, stats[hi] * 100, color=MUTED, lw=1)
        else:
            ax.hlines(y, 0, stats[col] * 100, color=color, lw=1.6)
        ax.plot(stats[col] * 100, y, "o", color=color, ms=6,
                markeredgecolor="white", markeredgewidth=1.2)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(pct))
        ax.set_xlabel(xlabel, color=INK, fontsize=9)
    a1.set_yticks(y)
    a1.set_yticklabels(stats["label"])
    a1.set_xlim(-2, 5)
    a1.set_ylim(-0.7, 1.7)
    fig.text(0.015, 0.95, "The edge seen in sample does not hold out of sample",
             fontsize=11, color=INK)
    fig.text(0.015, 0.895, "Every positive-value bet at Bet365, flat stakes",
             fontsize=8.5, color=MUTED)
    fig.subplots_adjust(left=0.23, right=0.97, top=0.8, bottom=0.2, wspace=0.12)
    fig.savefig(OUT / "edge_in_vs_out_of_sample.png", facecolor="white")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    train, test = arrays(load(TRAIN)), arrays(load(TEST))

    rows = []
    for label, a in [("In sample, 2019-22", train), ("Out of sample, 2022-25", test)]:
        v = value_bets(a)
        lo, hi = bootstrap_ci(v["returns"])
        rows.append({"label": label, "bets": len(v["returns"]), "ev": v["ev"].mean(),
                     "clv": v["clv"].mean(), "beat_close": (v["clv"] > 0).mean(),
                     "roi": v["returns"].mean(), "roi_lo": lo, "roi_hi": hi})
    stats = pd.DataFrame(rows)
    print(stats.round(3).to_string(index=False))
    plot_edge(stats)

    print("\nOut of sample sizing")
    frac = []
    for f in (0.1, 0.25, 0.5, 1.0):
        r = simulate(test, fractional(f))
        frac.append((f, r["drawdown"], r["growth"]))
        print(f"  {f:g} Kelly: {r['bets']} bets, final {r['final']:.3f}, "
              f"drawdown {r['drawdown']:.1%}")
    rck = []
    for alpha in (0.9, 0.8, 0.7, 0.5):
        r = simulate(test, lambda p, o, a=alpha: risk_kelly(p, o, alpha=a, beta=0.1))
        rck.append((alpha, r["drawdown"], r["growth"]))
        print(f"  RCK alpha={alpha}: {r['bets']} bets, final {r['final']:.3f}, "
              f"drawdown {r['drawdown']:.1%}")
    r = simulate(test, lambda p, o: robust_kelly(p, o, eps=0.02))
    print(f"  Robust Kelly eps=0.02: {r['bets']} bets")
    plot_frontier(frac, rck)

    plot_paths(seasons=test["season"], runs={
        "Full Kelly": simulate(test, fractional(1.0)),
        "Half Kelly": simulate(test, fractional(0.5)),
        "Risk-constrained": simulate(test, lambda p, o: risk_kelly(p, o, 0.7, 0.1)),
    })


if __name__ == "__main__":
    main()
