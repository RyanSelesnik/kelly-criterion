"""Tufte-style figures: serif type, range frames, direct labels, no legends."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from kelly.data import OUT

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


def _spread(ys: list[float], gap: float) -> list[float]:
    """Nudge label positions apart so none are closer than gap."""
    order = np.argsort(ys)
    out = np.array(ys, dtype=float)
    for a, b in zip(order[:-1], order[1:]):
        out[b] = max(out[b], out[a] + gap)
    return list(out)


def plot_paths(runs: dict[str, dict], name: str = "bankroll_out_of_sample.png",
               title: str = "Risk-constrained Kelly gives up some growth for a much smaller drawdown",
               subtitle: str = "Out of sample, Premier League 2022/23 to 2024/25, bets at Bet365 odds") -> None:
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    tufte(ax)
    ax.axhline(1.0, color=MUTED, lw=0.6, ls=(0, (2, 3)))
    top = max(r["path"].max() for r in runs.values())
    ys = _spread([r["path"][-1] for r in runs.values()],
                 0.06 * (top - min(r["path"].min() for r in runs.values())))
    for (label, r), color, y in zip(runs.items(), SERIES, ys):
        ax.plot(r["path"], color=color, lw=1.3)
        ax.annotate(f"{label}  {r['final']:.3f}", xy=(len(r["path"]) - 1, y),
                    xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=9, color=INK)
    n = len(next(iter(runs.values()))["path"])
    ax.set_xlim(0, n * 1.22)
    ax.xaxis.set_major_locator(plt.MaxNLocator(4))
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.yaxis.set_major_locator(plt.MaxNLocator(4))
    lows = min(r["path"].min() for r in runs.values())
    range_frame(ax, [0, n - 1], [lows, top])
    ax.set_xlabel("Match number", color=INK, fontsize=9)
    ax.set_ylabel("Bankroll (start = 1)", color=INK, fontsize=9)
    titles(fig, title, subtitle)
    fig.savefig(OUT / name, facecolor="white")
    plt.close(fig)


def plot_frontier(frac: list[tuple], rck: list[tuple]) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    tufte(ax)
    for pts, label, color, fmt, dy in [(frac, "Fractional Kelly", SERIES[0], "{:g}× Kelly", 8),
                                       (rck, "Risk-constrained Kelly", SERIES[1], "α = {:g}", -13)]:
        x = [d * 100 for _, d, _ in pts]
        y = [g * 1000 for _, _, g in pts]
        ax.plot(x, y, color=color, lw=1.3, marker="o", ms=4,
                markeredgecolor="white", markeredgewidth=1.2)
        ax.annotate(label, xy=(x[-1], y[-1]), xytext=(8, -2),
                    textcoords="offset points", va="center", fontsize=9, color=INK)
    ax.set_xlim(left=0, right=max(d for _, d, _ in frac) * 100 * 1.3)
    allx = [d * 100 for _, d, _ in frac + rck]
    ally = [g * 1000 for _, _, g in frac + rck]
    range_frame(ax, allx, [0, max(ally)])
    ax.set_ylim(bottom=0)
    ax.xaxis.set_major_locator(plt.MultipleLocator(5))
    ax.yaxis.set_major_locator(plt.MultipleLocator(0.03))
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: pct(v, signed=False)))
    ax.set_xlabel("Worst drawdown", color=INK, fontsize=9)
    ax.set_ylabel("Log growth per 1,000 matches", color=INK, fontsize=9)
    titles(fig, "Both methods trace the same growth-drawdown trade-off",
           "Out of sample, 2022/23 to 2024/25, up and to the left is better")
    fig.savefig(OUT / "growth_vs_drawdown.png", facecolor="white")
    plt.close(fig)


def plot_edge(stats: pd.DataFrame, name: str = "edge_in_vs_out_of_sample.png",
              title: str = "The edge seen in sample does not hold out of sample",
              subtitle: str = "Every positive-value bet at Bet365, flat stakes") -> None:
    y = np.arange(len(stats))[::-1]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8, 2.3 + 0.5 * len(stats)), dpi=150, sharey=True,
                                 gridspec_kw={"wspace": 0.12})
    clv_label = "Closing line value (95% interval)" if "clv_lo" in stats else "Closing line value"
    panels = [(a1, "clv", None, None, clv_label, SERIES[0]),
              (a2, "roi", "roi_lo", "roi_hi", "Return on stake (95% bootstrap interval)",
               SERIES[1])]
    for ax, col, lo, hi, xlabel, color in panels:
        tufte(ax)
        ax.axvline(0, color=MUTED, lw=0.6)
        if lo is None and "clv_lo" in stats:
            lo, hi = "clv_lo", "clv_hi"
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
    a1.set_xlim(min(-2, stats["clv"].min() * 100 - 1), max(5, stats["clv"].max() * 100 + 1))
    a1.set_ylim(-0.7, len(stats) - 0.3)
    fig.text(0.015, 0.95, title, fontsize=11, color=INK)
    fig.text(0.015, 0.895, subtitle, fontsize=8.5, color=MUTED)
    fig.subplots_adjust(left=0.23, right=0.97, top=0.8, bottom=0.2, wspace=0.12)
    fig.savefig(OUT / name, facecolor="white")
    plt.close(fig)


def plot_benchmark(table: pd.DataFrame) -> None:
    t = table.sort_values("median").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 3.8), dpi=150)
    tufte(ax)
    ax.axvline(1.0, color=MUTED, lw=0.6, ls=(0, (2, 3)))
    for i, r in t.iterrows():
        if r["ruin"] > 0.5:
            ax.annotate("bankrupt in every run", xy=(0.76, i), va="center",
                        fontsize=9, color=INK, style="italic")
            continue
        ax.hlines(i, r["q05"], r["q95"], color=MUTED, lw=1)
        ax.plot(r["median"], i, "o", color=SERIES[0], ms=6,
                markeredgecolor="white", markeredgewidth=1.2)
    ax.set_yticks(np.arange(len(t)))
    ax.set_yticklabels(t["strategy"])
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0.75, 1.2)
    ax.xaxis.set_major_locator(plt.MultipleLocator(0.1))
    alive = t[t["ruin"] < 0.5]
    range_frame(ax, [alive["q05"].min(), alive["q95"].max()], [0, len(t) - 1])
    ax.set_xlabel("Final bankroll (dot: median, line: 5th to 95th percentile)",
                  color=INK, fontsize=9)
    fig.text(0.015, 0.95, "Kelly variants survive, max Sharpe goes bankrupt",
             fontsize=11, color=INK)
    fig.text(0.015, 0.905, "Out of sample, 2022/23 to 2024/25, matchday portfolios at "
             "Bet365 odds, settings tuned in sample", fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(OUT / "benchmark_strategies.png", facecolor="white")
    plt.close(fig)


def plot_calibration(curves: dict[str, tuple[np.ndarray, np.ndarray]]) -> None:
    """Reliability diagram: predicted probability against observed frequency."""
    fig, ax = plt.subplots(figsize=(5.2, 4.6), dpi=150)
    tufte(ax)
    ax.plot([0, 0.8], [0, 0.8], color=MUTED, lw=0.6, ls=(0, (2, 3)))
    for (label, (x, y)), color, dy in zip(curves.items(), SERIES, (6, -8)):
        ax.plot(x, y, color=color, lw=1.3, marker="o", ms=4,
                markeredgecolor="white", markeredgewidth=1)
        ax.annotate(label, xy=(x[-1], y[-1]), xytext=(6, dy), textcoords="offset points",
                    va="center", fontsize=9, color=INK)
    ax.set_xlim(0, 0.9)
    ax.set_ylim(0, 0.85)
    ax.xaxis.set_major_locator(plt.MultipleLocator(0.2))
    ax.yaxis.set_major_locator(plt.MultipleLocator(0.2))
    range_frame(ax, [0, 0.8], [0, 0.8])
    ax.set_xlabel("Predicted probability", color=INK, fontsize=9)
    ax.set_ylabel("Observed frequency", color=INK, fontsize=9)
    titles(fig, "The goals model is as well calibrated as the market, yet adds nothing",
           "Out of sample, all outcomes, binned by predicted probability")
    fig.savefig(OUT / "calibration.png", facecolor="white")
    plt.close(fig)
