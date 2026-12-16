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
    ax.spines["bottom"].set_bounds(float(np.min(x)), float(np.max(x)))
    ax.spines["left"].set_bounds(float(np.min(y)), float(np.max(y)))


def titles(fig, title: str, subtitle: str) -> None:
    fig.text(0.015, 0.95, title, fontsize=11, color=INK)
    fig.text(0.015, 0.905, subtitle, fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.88))


def pct(v, _=None, signed: bool = True) -> str:
    return "0%" if round(v, 1) == 0 else (f"{v:+.0f}%" if signed else f"{v:.0f}%")


def _spread(ys: list[float], gap: float) -> list[float]:
    """Nudge label positions apart so none are closer than gap."""
    order = np.argsort(ys)
    out = np.array(ys, dtype=float)
    for a, b in zip(order[:-1], order[1:]):
        out[b] = max(out[b], out[a] + gap)
    return list(out)


def plot_paths(runs: dict[str, dict], name: str = "bankroll_out_of_sample.png",
               title: str = "Risk-constrained Kelly cuts drawdown sharply out of sample",
               subtitle: str = "Out of sample, Premier League 2022/23 to 2024/25, bets at Bet365 odds",
               xlabel: str = "Matchday") -> None:
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    tufte(ax)
    ax.axhline(1.0, color=MUTED, lw=0.6, ls=(0, (2, 3)))
    top = max(r["path"].max() for r in runs.values())
    lows = min(r["path"].min() for r in runs.values())
    span = max(top - lows, 0.05)
    ys = _spread([r["path"][-1] for r in runs.values()], 0.075 * span)
    for (label, r), color, y in zip(runs.items(), SERIES, ys):
        ax.plot(r["path"], color=color, lw=1.35)
        ax.annotate(f"{label}  {r['final']:.3f}", xy=(len(r["path"]) - 1, y),
                    xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=9, color=INK)
    n = max(len(r["path"]) for r in runs.values())
    ax.set_xlim(0, n * 1.38)
    xticks = [t for t in plt.MaxNLocator(4).tick_values(0, n - 1) if 0 <= t <= n - 1]
    ax.set_xticks(xticks)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ylo, yhi = min(lows, 1.0), max(top, 1.0)
    yticks = [t for t in plt.MaxNLocator(4).tick_values(ylo, yhi) if ylo - 1e-9 <= t <= yhi + 1e-9]
    if yticks:
        ax.set_yticks(yticks)
    range_frame(ax, [0, n - 1], [ylo, yhi])
    ax.set_xlabel(xlabel, color=INK, fontsize=9)
    ax.set_ylabel("Bankroll (start = 1)", color=INK, fontsize=9)
    titles(fig, title, subtitle)
    fig.savefig(OUT / name, facecolor="white")
    plt.close(fig)


def plot_frontier(frac: list[tuple], rck: list[tuple]) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    tufte(ax)
    ax.axhline(0.0, color=MUTED, lw=0.6, ls=(0, (2, 3)))
    for pts, label, color, dy in [(frac, "Fractional Kelly", SERIES[0], 4),
                                  (rck, "Risk-constrained Kelly", SERIES[1], -8)]:
        x = [d * 100 for _, d, _ in pts]
        y = [g * 100 for _, _, g in pts]
        ax.plot(x, y, color=color, lw=1.35, marker="o", ms=4.5,
                markeredgecolor="white", markeredgewidth=1.2)
        ax.annotate(label, xy=(x[-1], y[-1]), xytext=(8, dy),
                    textcoords="offset points", va="center", fontsize=9, color=INK)
    allx = [d * 100 for _, d, _ in frac + rck]
    ally = [g * 100 for _, _, g in frac + rck]
    xhi = max(allx)
    ax.set_xlim(left=0, right=xhi * 1.34)
    ylo, yhi = min(min(ally), 0.0), max(max(ally), 0.0)
    pad = max((yhi - ylo) * 0.15, 0.005)
    ax.set_ylim(ylo - pad, yhi + pad)
    range_frame(ax, [0.0, xhi], [ylo, yhi])
    xticks = [t for t in plt.MaxNLocator(4).tick_values(0.0, xhi) if 0.0 <= t <= xhi + 1e-9]
    yticks = [t for t in plt.MaxNLocator(4).tick_values(ylo, yhi) if ylo - 1e-9 <= t <= yhi + 1e-9]
    ax.set_xticks(xticks)
    ax.set_yticks(yticks)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: pct(v, signed=False)))
    ax.set_xlabel("Worst drawdown", color=INK, fontsize=9)
    ax.set_ylabel("Log growth per 100 matchdays", color=INK, fontsize=9)
    titles(fig, "Both methods trace the same growth-drawdown trade-off",
           "Out of sample, Premier League 2022/23 to 2024/25, up and to the left is better")
    fig.savefig(OUT / "growth_vs_drawdown.png", facecolor="white")
    plt.close(fig)


def plot_edge(stats: pd.DataFrame, name: str = "edge_in_vs_out_of_sample.png",
              title: str = "The edge seen in sample does not hold out of sample",
              subtitle: str = "Every positive-value bet at Bet365, flat stakes") -> None:
    y = np.arange(len(stats))[::-1]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.4, 2.3 + 0.55 * len(stats)), dpi=150, sharey=True,
                                 gridspec_kw={"wspace": 0.12})
    clv_label = "Closing line value (95% clustered CI)" if "clv_lo" in stats else "Closing line value"
    panels = [(a1, "clv", "clv_lo" if "clv_lo" in stats else None,
               "clv_hi" if "clv_hi" in stats else None, clv_label, SERIES[0]),
              (a2, "roi", "roi_lo", "roi_hi", "Return on stake (95% clustered CI)", SERIES[1])]
    for ax, col, lo, hi, xlabel, color in panels:
        tufte(ax)
        ax.axvline(0, color=MUTED, lw=0.6)
        if lo:
            ax.hlines(y, stats[lo] * 100, stats[hi] * 100, color=MUTED, lw=1.1)
        else:
            ax.hlines(y, 0, stats[col] * 100, color=color, lw=1.6)
        ax.plot(stats[col] * 100, y, "o", color=color, ms=6,
                markeredgecolor="white", markeredgewidth=1.2)
        for yi, val in zip(y, stats[col] * 100):
            fmt = f"{val:+.2f}%" if col == "clv" else f"{val:+.1f}%"
            ax.annotate(fmt, xy=(val, yi), xytext=(0, 8),
                        textcoords="offset points", ha="center", fontsize=7.8, color=INK)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(pct))
        ax.set_xlabel(xlabel, color=INK, fontsize=9)
    a1.set_yticks(y)
    a1.set_yticklabels(stats["label"], fontsize=8.5)
    c_min = (stats["clv_lo"].min() if "clv_lo" in stats else stats["clv"].min()) * 100
    c_max = (stats["clv_hi"].max() if "clv_hi" in stats else stats["clv"].max()) * 100
    a1.set_xlim(min(-2.0, c_min - 1.2), max(4.0, c_max + 1.2))
    a1.set_ylim(-0.6, len(stats) - 0.15)
    fig.text(0.015, 0.95, title, fontsize=11, color=INK)
    fig.text(0.015, 0.895, subtitle, fontsize=8.5, color=MUTED)
    fig.subplots_adjust(left=0.31, right=0.97, top=0.79, bottom=0.19, wspace=0.12)
    fig.savefig(OUT / name, facecolor="white")
    plt.close(fig)


def plot_benchmark(table: pd.DataFrame) -> None:
    t = table.sort_values("median").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 4.0), dpi=150)
    tufte(ax)
    ax.axvline(1.0, color=MUTED, lw=0.6, ls=(0, (2, 3)))
    alive = t[t["ruin"] < 0.5]
    alo, ahi = float(alive["q05"].min()), float(alive["q95"].max())
    xlo = min(0.90, alo - 0.03)
    xhi = max(1.09, ahi + 0.03)
    for i, r in t.iterrows():
        if r["ruin"] > 0.5:
            ax.annotate("bankrupt in every run", xy=(xlo + 0.005, i), va="center",
                        fontsize=9, color=INK, style="italic")
            continue
        ax.hlines(i, r["q05"], r["q95"], color=MUTED, lw=1.1)
        ax.plot(r["median"], i, "o", color=SERIES[0], ms=6,
                markeredgecolor="white", markeredgewidth=1.2)
    ax.set_yticks(np.arange(len(t)))
    ax.set_yticklabels(t["strategy"])
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(xlo, xhi)
    xticks = [t for t in plt.MaxNLocator(5).tick_values(alo, ahi) if alo - 1e-9 <= t <= ahi + 1e-9]
    ax.set_xticks(xticks)
    range_frame(ax, [alo, ahi], [0, len(t) - 1])
    ax.set_xlabel("Final bankroll (dot: median, line: 5th to 95th percentile)",
                  color=INK, fontsize=9)
    fig.text(0.015, 0.95, "Kelly variants survive, max Sharpe goes bankrupt",
             fontsize=11, color=INK)
    fig.text(0.015, 0.905, "Out of sample, Premier League 2022/23 to 2024/25, Power-devigged "
             "matchday portfolios, settings tuned in sample", fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(OUT / "benchmark_strategies.png", facecolor="white")
    plt.close(fig)


def plot_calibration(curves: dict[str, tuple[np.ndarray, np.ndarray]],
                     title: str = "Dixon-Coles, shots and ratings narrow the gap, yet trail the market",
                     subtitle: str = "Out of sample, 22 leagues, all outcomes binned by predicted probability") -> None:
    """Reliability diagram: predicted probability against observed frequency."""
    fig, ax = plt.subplots(figsize=(6.2, 4.6), dpi=150)
    tufte(ax)
    ax.plot([0, 0.82], [0, 0.82], color=MUTED, lw=0.6, ls=(0, (2, 3)))
    ys = _spread([y[-1] for _, y in curves.values()], 0.045)
    for (label, (x, y)), color, ylab in zip(curves.items(), SERIES, ys):
        ax.plot(x, y, color=color, lw=1.35, marker="o", ms=4,
                markeredgecolor="white", markeredgewidth=1.0)
        ax.annotate(label, xy=(x[-1], ylab), xytext=(7, 0), textcoords="offset points",
                    va="center", fontsize=8.5, color=INK)
    ax.set_xlim(0, 1.08)
    ax.set_ylim(0, 0.85)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
    range_frame(ax, [0, 0.82], [0, 0.82])
    ax.set_xlabel("Predicted probability", color=INK, fontsize=9)
    ax.set_ylabel("Observed frequency", color=INK, fontsize=9)
    titles(fig, title, subtitle)
    fig.savefig(OUT / "calibration.png", facecolor="white")
    plt.close(fig)


def plot_flb_and_logloss(bucket_labels: list[str], err_prop: np.ndarray,
                         err_pow: np.ndarray, se_emp: np.ndarray,
                         prob_df: pd.DataFrame) -> None:
    """Two-panel Tufte figure: FLB calibration error (+/- 1 SE, bucket n) and OOS log-loss."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.8, 4.3), dpi=150,
                                 gridspec_kw={"width_ratios": [1.3, 1.0], "wspace": 0.44})
    # Panel 1: FLB error (predicted - observed, pp) with +/- 1 SE whiskers and sample counts
    tufte(a1)
    x = np.arange(len(bucket_labels))
    a1.axhline(0.0, color=MUTED, lw=0.6, ls=(0, (2, 3)))
    a1.vlines(x, (err_prop - se_emp) * 100, (err_prop + se_emp) * 100, color=SERIES[1], lw=0.7, alpha=0.45)
    a1.vlines(x, (err_pow - se_emp) * 100, (err_pow + se_emp) * 100, color=SERIES[0], lw=0.7, alpha=0.45)
    a1.plot(x, err_prop * 100, color=SERIES[1], lw=1.4, marker="o", ms=4.5,
            markeredgecolor="white", markeredgewidth=1.0)
    a1.plot(x, err_pow * 100, color=SERIES[0], lw=1.4, marker="o", ms=4.5,
            markeredgecolor="white", markeredgewidth=1.0)
    a1.annotate("Proportional", xy=(x[0], err_prop[0] * 100), xytext=(8, -11),
                textcoords="offset points", fontsize=8.5, color=SERIES[1])
    a1.annotate("Power", xy=(x[0], err_pow[0] * 100), xytext=(8, 8),
                textcoords="offset points", fontsize=8.5, color=SERIES[0])
    a1.set_xticks(x)
    a1.set_xticklabels(bucket_labels, fontsize=7.6)
    ylo = min((err_prop - se_emp).min(), (err_pow - se_emp).min()) * 100
    yhi = max((err_prop + se_emp).max(), (err_pow + se_emp).max()) * 100
    pad = max((yhi - ylo) * 0.14, 0.3)
    a1.set_ylim(ylo - pad, yhi + pad)
    yticks = [t for t in plt.MaxNLocator(5).tick_values(ylo, yhi) if ylo - 0.1 <= t <= yhi + 0.1]
    a1.set_yticks(yticks)
    a1.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:+.1f} pp" if abs(v) > 1e-6 else "0"))
    range_frame(a1, [0, len(x) - 1], [ylo, yhi])
    a1.set_xlabel("Bet365 decimal odds bucket (and outcome count)", color=INK, fontsize=8.8)
    a1.set_ylabel("Predicted − observed probability (±1 SE)", color=INK, fontsize=8.8)

    # Panel 2: Out-of-sample Log-Loss dot plot (clean: no dotted leader lines, plain English)
    tufte(a2)
    sub = prob_df[~prob_df["model"].str.contains("oracle", case=False)].copy()
    sub = sub.sort_values("log_loss", ascending=False).reset_index(drop=True)
    short = {
        "Pinnacle proportional (old)": "Pinnacle (proportional)",
        "Market Avg Power": "Market average (Power)",
        "Pinnacle Shin (1993)": "Pinnacle (Shin)",
        "Pinnacle Power (Clarke 2017)": "Pinnacle (Power)",
        "Cross-Market Consensus (10p)": "Cross-market consensus",
    }
    labels = [short.get(m, m) for m in sub["model"]]
    y = np.arange(len(sub))
    vals = sub["log_loss"].to_numpy()
    xmin, xmax = vals.min(), vals.max()
    xpad = (xmax - xmin) * 0.14
    for i, (val, lbl) in enumerate(zip(vals, labels)):
        col = SERIES[2] if "consensus" in lbl else (SERIES[1] if "proportional" in lbl else SERIES[0])
        a2.plot(val, i, "o", color=col, ms=6.2, markeredgecolor="white", markeredgewidth=1.1)
        a2.annotate(f"{val:.5f}", xy=(val, i), xytext=(7, 0),
                    textcoords="offset points", va="center", fontsize=8.2, color=INK)
    a2.set_yticks(y)
    a2.set_yticklabels(labels, fontsize=8.3)
    a2.spines["left"].set_visible(False)
    a2.tick_params(axis="y", length=0)
    a2.set_xlim(xmin - xpad, xmax + (xmax - xmin) * 0.58)
    a2.set_ylim(-0.6, len(sub) - 0.4)
    a2.set_xticks([round(xmin, 4), round(0.5 * (xmin + xmax), 4), round(xmax, 4)])
    a2.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.4f}"))
    range_frame(a2, [xmin, xmax], [0, len(sub) - 1])
    a2.set_xlabel("Out-of-sample log-loss (lower is better)", color=INK, fontsize=8.8)

    fig.text(0.015, 0.95, "Power margin removal reduces favourite-longshot bias; consensus beats Pinnacle",
             fontsize=11, color=INK)
    fig.text(0.015, 0.895, "Out of sample, 22 European leagues (2022/23 to 2024/25, 23,223 matches, 69,669 outcomes)",
             fontsize=8.5, color=MUTED)
    fig.subplots_adjust(left=0.09, right=0.97, top=0.81, bottom=0.20, wspace=0.46)
    fig.savefig(OUT / "flb_devigging_audit.png", facecolor="white")
    plt.close(fig)


def plot_fundamentals_and_winners_curse(fund_rows: list[tuple[str, float]],
                                        ev_tr: np.ndarray, clv_tr: np.ndarray,
                                        ev_te: np.ndarray, clv_te: np.ndarray,
                                        a_wc: float, b_wc: float) -> None:
    """Two-panel Tufte figure: fundamental model ablation and in/out-of-sample Winner's Curse."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.8, 4.3), dpi=150,
                                 gridspec_kw={"width_ratios": [1.0, 1.2], "wspace": 0.34})
    # Panel 1: Fundamental ablation (no leader lines, plain English)
    tufte(a1)
    y = np.arange(len(fund_rows))
    vals = np.array([v for _, v in fund_rows])
    lbls = [k for k, _ in fund_rows]
    xmin, xmax = vals.min(), vals.max()
    for i, (lbl, val) in enumerate(fund_rows):
        col = SERIES[2] if "Pinnacle" in lbl else (SERIES[0] if "ratings" in lbl else (SERIES[1] if "Baseline" in lbl else MUTED))
        a1.plot(val, i, "o", color=col, ms=6.2, markeredgecolor="white", markeredgewidth=1.1)
        a1.annotate(f"{val:.4f}", xy=(val, i), xytext=(7, 0),
                    textcoords="offset points", va="center", fontsize=8.2, color=INK)
    a1.set_yticks(y)
    a1.set_yticklabels(lbls, fontsize=8.4)
    a1.spines["left"].set_visible(False)
    a1.tick_params(axis="y", length=0)
    a1.set_xlim(xmin - 0.002, xmax + 0.007)
    a1.set_ylim(-0.6, len(fund_rows) - 0.4)
    a1.set_xticks([0.996, 1.005, 1.014])
    a1.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.3f}"))
    range_frame(a1, [xmin, xmax], [0, len(fund_rows) - 1])
    a1.set_xlabel("Out-of-sample log-loss (lower is better)", color=INK, fontsize=8.8)

    # Panel 2: Winner's Curse showing BOTH in-sample OOF (where shrinkage is fitted) and out-of-sample test
    tufte(a2)
    ex_tr, cy_tr = ev_tr * 100, clv_tr * 100
    ex_te, cy_te = ev_te * 100, clv_te * 100
    xmax2 = max(ex_tr.max(), ex_te.max(), 6.5)
    grid = np.linspace(0.0, xmax2, 50)
    a2.axhline(0.0, color=MUTED, lw=0.5)
    a2.plot(grid, grid, color=MUTED, lw=0.75, ls=(0, (2, 3)))
    a2.plot(grid, (a_wc + b_wc * (grid / 100)) * 100, color=SERIES[0], lw=1.3)
    a2.plot(ex_tr, cy_tr, "^", color=MUTED, ms=5.0, markeredgecolor="white", markeredgewidth=0.7)
    a2.plot(ex_te, cy_te, "o", color=SERIES[1], ms=5.5, markeredgecolor="white", markeredgewidth=1.0)
    a2.annotate("Naive CLV = EV", xy=(xmax2 * 0.72, xmax2 * 0.72), xytext=(-14, 10),
                textcoords="offset points", fontsize=8.0, color=MUTED)
    a2.annotate(f"In-sample fit ({b_wc:.2f}× EV)", xy=(xmax2 * 0.74, (a_wc + b_wc * xmax2 * 0.74 / 100) * 100),
                xytext=(-16, -16), textcoords="offset points", fontsize=8.2, color=SERIES[0])
    a2.annotate("Out-of-sample bins", xy=(ex_te[-1], cy_te[-1]), xytext=(-56, 9),
                textcoords="offset points", fontsize=8.0, color=SERIES[1])
    a2.annotate("In-sample bins", xy=(ex_tr[-1], cy_tr[-1]), xytext=(-44, -14),
                textcoords="offset points", fontsize=7.8, color=MUTED)
    ylo = min(-0.5, cy_tr.min() - 0.4, cy_te.min() - 0.4)
    yhi = max(xmax2, cy_te.max() + 0.5)
    a2.set_xlim(0.0, xmax2 * 1.08)
    a2.set_ylim(ylo, yhi * 1.05)
    range_frame(a2, [0.0, xmax2], [ylo, yhi])
    a2.xaxis.set_major_locator(plt.MaxNLocator(4))
    a2.yaxis.set_major_locator(plt.MaxNLocator(4))
    a2.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: pct(v, signed=False)))
    a2.yaxis.set_major_formatter(plt.FuncFormatter(pct))
    a2.set_xlabel("Predicted expected value (Cross-market consensus)", color=INK, fontsize=8.8)
    a2.set_ylabel("Realised Power closing line value", color=INK, fontsize=8.8)

    fig.text(0.015, 0.95, "Better fundamentals cut log-loss by 130 nats; realised edge trails plug-in EV",
             fontsize=11, color=INK)
    fig.text(0.015, 0.895, "Left: 21,772 test matches without current odds. Right: binned EV vs closing value (in-sample fit used for shrinkage)",
             fontsize=8.5, color=MUTED)
    fig.subplots_adjust(left=0.22, right=0.97, top=0.81, bottom=0.18, wspace=0.30)
    fig.savefig(OUT / "model_ablation_and_winners_curse.png", facecolor="white")
    plt.close(fig)


def plot_multimarket(flat_df: pd.DataFrame, runs: dict[str, dict],
                     season_breaks: list[tuple[int, str]] | None = None) -> None:
    """Two-panel Tufte figure: multi-market flat ROI (clustered 95% CI) and equal-leverage bankroll paths."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.3), dpi=150,
                                 gridspec_kw={"width_ratios": [1.0, 1.48], "wspace": 0.28})
    # Panel 1: Flat ROI with matchday-clustered 95% CIs
    tufte(a1)
    y = np.arange(len(flat_df))[::-1]
    a1.axvline(0.0, color=MUTED, lw=0.6)
    nice_name = {
        "1X2 Consensus (EV > 0%)": "Match result (1X2)",
        "Asian Handicap (EV > 0%)": "Asian Handicap",
        "O/U 2.5 Consensus (EV > 0%)": "Over/Under 2.5",
        "Combined 3-Market (EV > 0%)": "All three markets",
    }
    labels = [f"{nice_name.get(row['label'], row['label'])}\n(n = {int(row['bets']):,})"
              for _, row in flat_df.iterrows()]
    a1.hlines(y, flat_df["roi_lo"] * 100, flat_df["roi_hi"] * 100, color=MUTED, lw=1.1)
    for yi, (_, row) in zip(y, flat_df.iterrows()):
        col = SERIES[2] if "Combined" in row["label"] else SERIES[0]
        a1.plot(row["roi"] * 100, yi, "o", color=col, ms=6.2,
                markeredgecolor="white", markeredgewidth=1.1)
        a1.annotate(f"{row['roi']*100:+.1f}%", xy=(row["roi"] * 100, yi), xytext=(0, 8),
                    textcoords="offset points", ha="center", fontsize=8, color=INK)
    a1.set_yticks(y)
    a1.set_yticklabels(labels, fontsize=8.2)
    a1.spines["left"].set_visible(False)
    a1.tick_params(axis="y", length=0)
    a1.xaxis.set_major_formatter(plt.FuncFormatter(pct))
    xlo = min(-5.0, float(flat_df["roi_lo"].min()) * 100 - 2.0)
    xhi = max(15.0, float(flat_df["roi_hi"].max()) * 100 + 2.0)
    a1.set_xlim(xlo, xhi)
    a1.set_ylim(-0.6, len(flat_df) - 0.25)
    a1.xaxis.set_major_locator(plt.MaxNLocator(4))
    a1.set_xlabel("Flat return on stake (95% clustered CI)", color=INK, fontsize=8.8)

    # Panel 2: Equal-leverage calendar-aligned simultaneous bankroll paths with season markers
    tufte(a2)
    a2.axhline(1.0, color=MUTED, lw=0.6, ls=(0, (2, 3)))
    top = max(r["path"].max() for r in runs.values())
    lows = min(r["path"].min() for r in runs.values())
    ylo, yhi = min(lows, 1.0), max(top, 1.0)
    if season_breaks:
        for idx_s, s_lbl in season_breaks:
            if idx_s > 0:
                a2.axvline(idx_s, color=MUTED, lw=0.5, ls=(0, (1, 3)), alpha=0.6)
            a2.text(idx_s + 8, yhi + (yhi - ylo) * 0.03, s_lbl, fontsize=7.6, color=MUTED)
    span = max(yhi - ylo, 0.05)
    ys = _spread([r["path"][-1] for r in runs.values()], 0.095 * span)
    for (label, r), color, y_lab in zip(runs.items(), [SERIES[0], SERIES[1], SERIES[2]], ys):
        a2.plot(r["path"], color=color, lw=1.35)
        a2.annotate(f"{label}  {r['final']:.3f}", xy=(len(r["path"]) - 1, y_lab),
                    xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=8.2, color=INK)
    n = max(len(r["path"]) for r in runs.values())
    a2.set_xlim(0, n * 1.68)
    a2.set_ylim(ylo - span * 0.06, yhi + span * 0.14)
    xticks = [t for t in plt.MaxNLocator(4).tick_values(0, n - 1) if 0 <= t <= n - 1]
    a2.set_xticks(xticks)
    yticks = [t for t in plt.MaxNLocator(4).tick_values(ylo, yhi) if ylo - 1e-9 <= t <= yhi + 1e-9]
    if yticks:
        a2.set_yticks(yticks)
    range_frame(a2, [0, n - 1], [ylo, yhi])
    a2.set_xlabel("Matchday", color=INK, fontsize=8.8)
    a2.set_ylabel("Bankroll (start = 1)", color=INK, fontsize=8.8)

    fig.text(0.015, 0.95, "Simple 60/40 three-market Kelly beats fitted models and single-market baselines",
             fontsize=11, color=INK)
    fig.text(0.015, 0.895, "Out of sample, 22 leagues (2022–25), Bet365 odds, simultaneous matchday portfolios (3%–8% max drawdown)",
             fontsize=8.5, color=MUTED)
    fig.subplots_adjust(left=0.17, right=0.985, top=0.79, bottom=0.18, wspace=0.25)
    fig.savefig(OUT / "multimarket_portfolio.png", facecolor="white")
    plt.close(fig)
