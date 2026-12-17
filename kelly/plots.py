"""Tufte-style figures: serif type, range frames, minimal ink, direct labels."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from kelly.data import OUT  # noqa: E402

INK, MUTED = "#333333", "#8a8a8a"
SERIES = ("#257de0", "#f47230", "#00b894", "#7c6fa8")
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Palatino", "Charter", "Georgia", "DejaVu Serif"],
    "mathtext.fontset": "stix",
})


def style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
        ax.spines[side].set_linewidth(0.6)
        ax.spines[side].set_position(("outward", 5))
    ax.tick_params(colors=MUTED, labelcolor=INK, width=0.6, labelsize=8.5)


def range_frame(
    ax, x_bounds: tuple[float, float] | None = None, y_bounds: tuple[float, float] | None = None
) -> None:
    """Tufte range frame: spines span only the observed data range."""
    if x_bounds is not None:
        ax.spines["bottom"].set_bounds(*x_bounds)
    if y_bounds is not None:
        ax.spines["left"].set_bounds(*y_bounds)


def clean_categorical_y(ax, labels: list[str]) -> None:
    """Remove non-data vertical spine and ticks behind horizontal text labels."""
    ax.set_yticks(np.arange(len(labels)), labels)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=6)


def fmt_pct(value: float, _=None, signed: bool = False) -> str:
    if abs(value) < 1e-9:
        return "0%"
    sign = "+" if signed else ""
    decimals = 1 if abs(value - round(value)) > 1e-6 else 0
    return f"{value:{sign}.{decimals}f}%"


def fmt_mult(value: float, _=None) -> str:
    if value >= 1000:
        return f"{value:,.0f}×"
    if value >= 1:
        return f"{value:g}×"
    return f"{value:g}×"


def figure(
    nrows: int = 1,
    ncols: int = 1,
    width: float = 8.4,
    height: float = 4.2,
    **kwargs,
):
    fig, axes = plt.subplots(nrows, ncols, figsize=(width, height), dpi=150, **kwargs)
    for ax in np.atleast_1d(axes).ravel():
        style(ax)
    return fig, axes


def save(fig, name: str, title: str, subtitle: str, rect=(0, 0, 1, 0.87)) -> None:
    fig.text(0.015, 0.95, title, fontsize=11, color=INK)
    fig.text(0.015, 0.90, subtitle, fontsize=8.4, color=MUTED)
    fig.tight_layout(rect=rect)
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _spread(values: list[float], min_gap: float) -> list[float]:
    order = np.argsort(values)
    out = np.array(values, dtype=float)
    for lo_i, hi_i in zip(order[:-1], order[1:], strict=True):
        out[hi_i] = max(out[hi_i], out[lo_i] + min_gap)
    return list(out)


def plot_real_edge(table: pd.DataFrame) -> None:
    """Stacked small multiples: realised ROI (wide scale) above zoomed CLV (signal)."""
    seasons = table[table["season"] != "All"].reset_index(drop=True)
    x = np.arange(len(seasons))
    labels = [f"20{s[:2]}/{s[2:]}" for s in seasons["season"]]

    fig, (a_roi, a_clv) = figure(nrows=2, width=8.4, height=4.8, sharex=True)
    for ax, key, color, ylabel, yticks in (
        (a_roi, "roi", SERIES[1], "Realised ROI", [-15, 0, 15, 25]),
        (a_clv, "clv", SERIES[0], "Closing line value", [-1.0, 0.0, 1.0, 2.0]),
    ):
        ax.axhline(0.0, color=MUTED, lw=0.6, ls=(0, (2, 3)))
        y = 100 * seasons[key].to_numpy()
        lo, hi = 100 * seasons[f"{key}_lo"].to_numpy(), 100 * seasons[f"{key}_hi"].to_numpy()
        ax.vlines(x, lo, hi, color=color, lw=1.1, alpha=0.65)
        ax.plot(x, y, "o", color=color, ms=4.8, markeredgecolor="white", markeredgewidth=0.8)
        for xi, yi in zip(x, y, strict=True):
            fmt = f"{yi:+.2f}%" if key == "clv" else f"{yi:+.1f}%"
            ax.annotate(fmt, (xi, yi), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=7.6, color=INK)
        ax.set_yticks(yticks)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: fmt_pct(v, signed=True)))
        ax.set_ylabel(ylabel, color=color, fontsize=8.8)
        range_frame(ax, (0, len(x) - 1), (min(lo.min(), yticks[0]), max(hi.max(), yticks[-1])))

    a_roi.spines["bottom"].set_visible(False)
    a_roi.tick_params(axis="x", length=0)
    a_clv.set_xticks(x, labels)
    a_clv.set_xlim(-0.4, len(x) - 0.1)
    save(
        fig,
        "real_edge_by_season.png",
        "Realised return swings ±20%; zoomed CLV shows a tiny, fading edge (+0.34% overall)",
        "Bet365 value bets vs Pinnacle fair price, 22 leagues; "
        "dots are means with 95% day-clustered CIs",
    )


def plot_real_same_day(diag: list[dict]) -> None:
    """Clean dot plot of pair correlations (no heavy bars for +1% / +4% CI widening)."""
    fig, ax = figure(width=8.6, height=3.1)
    y = np.arange(len(diag))
    ax.axvline(0.0, color=MUTED, lw=0.6, ls=(0, (2, 3)))

    for yi, row in zip(y, diag, strict=True):
        ax.hlines(yi + 0.14, 0.0, row["r_day"], color=SERIES[0], lw=1.5)
        ax.plot(row["r_day"], yi + 0.14, "o", color=SERIES[0], ms=5.5)
        ax.text(
            max(row["r_day"], 0.0) + 0.015,
            yi + 0.14,
            f"{row['r_day']:+.3f}  different matches, same day ({row['n_day']:,} pairs; "
            f"CI {row['ci_widen']:+.0%})",
            color=SERIES[0],
            fontsize=8.1,
            va="center",
        )
        ax.hlines(yi - 0.14, 0.0, row["r_match"], color=SERIES[1], lw=1.5)
        ax.plot(row["r_match"], yi - 0.14, "o", color=SERIES[1], ms=5.5)
        ax.text(
            max(row["r_match"], 0.0) + 0.015,
            yi - 0.14,
            f"{row['r_match']:+.2f}  two outcomes of one match ({row['n_match']:,} pairs)",
            color=SERIES[1],
            fontsize=8.1,
            va="center",
        )

    clean_categorical_y(ax, [d["label"] for d in diag])
    ax.set_xlim(-0.24, 0.62)
    ax.set_xticks([-0.2, 0.0, 0.1, 0.2])
    range_frame(ax, (-0.2, 0.2))
    ax.set_ylim(-0.55, len(diag) - 0.45)
    ax.set_xlabel("Pairwise correlation between value bets", color=INK, fontsize=8.8)
    save(
        fig,
        "real_same_day.png",
        "Bets on different matches are independent (+0.003); only same-match outcomes are linked",
        "Intraclass correlation across 7,526 value bets; "
        "resampling whole days widens 95% CIs by only 1%–4%",
        rect=(0, 0, 1, 0.82),
    )


def plot_real_bankroll(results: dict, bet_dates: np.ndarray) -> None:
    """Log-scale bankroll paths including Risk-constrained Kelly, with light Flat 1% reference."""
    fig, ax = figure(width=9.0, height=4.4)
    ax.axhline(1.0, color=MUTED, lw=0.6, ls=(0, (2, 3)))
    x = np.r_[bet_dates[0], bet_dates]

    series_spec = (
        ("Flat 1% per bet", MUTED, 0.85, 0.6),
        ("Joint Kelly, full", SERIES[1], 1.35, 1.0),
        ("Joint Kelly, ½", SERIES[0], 1.35, 1.0),
        ("Risk-constrained Kelly", SERIES[3], 1.4, 1.0),
        ("Joint Kelly, ¼", SERIES[2], 1.4, 1.0),
    )
    log_ends = [np.log(results[name]["final"]) for name, *_ in series_spec]
    all_vals = np.concatenate([results[name]["path"] for name, *_ in series_spec])
    span = np.log(all_vals.max()) - np.log(all_vals.min())
    y_labels = np.exp(_spread(log_ends, 0.075 * span))

    for (name, color, lw, alpha), y_lab in zip(series_spec, y_labels, strict=True):
        path = results[name]["path"]
        ax.plot(x, path, color=color, lw=lw, alpha=alpha)
        ax.annotate(
            f"{name} ({path[-1]:.2f}×)",
            xy=(x[-1], y_lab),
            xytext=(6, 0),
            textcoords="offset points",
            color=color,
            fontsize=8.1,
            va="center",
        )

    ax.set_yscale("log")
    ticks = [0.5, 1.0, 2.0, 3.0, 5.0]
    ax.set_yticks(ticks, [fmt_mult(t) for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(x[0], x[-1] + pd.Timedelta(days=680))
    year_ticks = pd.to_datetime([f"{yr}-01-01" for yr in range(2019, 2026)])
    ax.set_xticks(year_ticks, [str(yr) for yr in range(2019, 2026)])
    x_lo, x_hi = mdates.date2num([x[0], x[-1]])
    range_frame(ax, (float(x_lo), float(x_hi)), (float(all_vals.min()), float(all_vals.max())))
    ax.set_ylabel("Bankroll (log scale, start = 1×)", color=INK, fontsize=8.8)
    save(
        fig,
        "real_bankroll.png",
        "Fractional and risk-constrained Kelly cut drawdown sharply (realised path was lucky)",
        "7,526 Bet365 value bets across 22 leagues (2018–25), "
        "sized jointly each matchday; Flat 1% shown muted",
    )


def plot_real_replays(results: dict) -> None:
    """Hero plot: actual wealth vs 2,000 closing-odds replays (human log ticks, direct values)."""
    fig, ax = figure(width=9.0, height=3.8)
    ax.axvline(1.0, color=MUTED, lw=0.6, ls=(0, (2, 3)))
    names = list(results)[::-1]

    for yi, name in enumerate(names):
        r = results[name]
        ax.hlines(yi, r["close_q05"], r["close_q95"], color=SERIES[0], lw=2.0, alpha=0.35)
        ax.plot(r["close_median"], yi, "o", color=SERIES[0], ms=5.5)
        ax.plot(r["final"], yi, "D", color=SERIES[1], ms=5.2)
        ax.annotate(
            f"{r['close_median']:.2f}×",
            (r["close_median"], yi),
            xytext=(0, -12),
            textcoords="offset points",
            color=SERIES[0],
            fontsize=7.6,
            ha="center",
        )
        ax.annotate(
            f"{r['final']:.2f}×",
            (r["final"], yi),
            xytext=(0, 8),
            textcoords="offset points",
            color=SERIES[1],
            fontsize=7.6,
            ha="center",
        )

    clean_categorical_y(ax, names)
    ax.set_xscale("log")
    ticks = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0]
    ax.set_xticks(ticks, [fmt_mult(t) for t in ticks])
    ax.minorticks_off()
    x_min = min(r["close_q05"] for r in results.values())
    x_max = max(max(r["close_q95"], r["final"]) for r in results.values())
    range_frame(ax, (x_min, x_max))
    ax.set_ylim(-0.65, len(names) - 0.15)
    top_r = results[names[-1]]
    ax.annotate(
        "closing-odds median (5th–95th)",
        (top_r["close_median"], len(names) - 1),
        xytext=(0, 11),
        textcoords="offset points",
        color=SERIES[0],
        fontsize=8,
        ha="center",
    )
    ax.annotate(
        "actual result",
        (top_r["final"], len(names) - 1),
        xytext=(0, 19),
        textcoords="offset points",
        color=SERIES[1],
        fontsize=8,
        ha="center",
    )
    ax.set_xlabel("Final bankroll after 7 seasons (log scale, start = 1×)", color=INK, fontsize=8.8)
    save(
        fig,
        "real_replays.png",
        "The actual results were lucky: at closing-line odds, Full Kelly loses 57% of the time",
        "Diamonds: realised 7-season wealth. Dots & bars: median and 5th–95th percentile "
        "of 2,000 closing-odds replays",
    )


def plot_real_drawdowns(results: dict) -> None:
    """Two-panel worst-case audit: Boyd's 10% bound (exact vs noisy p) + Cleveland dot 95th DD."""
    fig, (a1, a2) = figure(
        ncols=2, width=10.2, height=3.8, gridspec_kw={"width_ratios": [1.15, 1.0]}
    )
    names = list(results)[::-1]
    y = np.arange(len(names))

    # Left: Pr(wealth ever < 0.7) under exact p (Boyd theorem) vs closing p (noisy reality)
    a1.axvline(10.0, color=MUTED, lw=0.8, ls=(0, (2, 3)))
    a1.text(11.5, len(names) - 0.25, "Boyd 10% bound", color=MUTED, fontsize=7.8, va="center")
    for yi, name in zip(y, names, strict=True):
        r = results[name]
        ex, cl = 100 * r["exact_p_below_07"], 100 * r["close_p_below_07"]
        a1.hlines(yi, ex, cl, color=MUTED, lw=1.1)
        a1.plot(ex, yi, "o", color=SERIES[0], ms=5.5)
        a1.plot(cl, yi, "D", color=SERIES[1], ms=5.0)
        if "Risk" in name:
            a1.annotate(f"{ex:.1f}%", (ex, yi), xytext=(-4, -12), textcoords="offset points",
                        color=SERIES[0], fontsize=7.6, ha="center")
            a1.annotate(f"{cl:.0f}%", (cl, yi), xytext=(4, -12), textcoords="offset points",
                        color=SERIES[1], fontsize=7.6, ha="center")
    top = results[names[-1]]
    a1.annotate("exact p", (100 * top["exact_p_below_07"], len(names) - 1),
                xytext=(0, 9), textcoords="offset points", color=SERIES[0], fontsize=8, ha="center")
    a1.annotate("closing p", (100 * top["close_p_below_07"], len(names) - 1),
                xytext=(0, 9), textcoords="offset points", color=SERIES[1], fontsize=8, ha="center")
    clean_categorical_y(a1, names)
    a1.set_xlim(0, 100)
    a1.xaxis.set_major_formatter(plt.FuncFormatter(fmt_pct))
    range_frame(a1, (0, 100))
    a1.set_ylim(-0.65, len(names) - 0.05)
    a1.set_xlabel("Replays ever below 0.7× initial capital", color=INK, fontsize=8.8)

    # Right: Cleveland dot plot for 95th-percentile max drawdown (high data-ink ratio)
    dd95 = [100 * results[n]["close_dd_q95"] for n in names]
    cols = [
        SERIES[2] if ("Risk" in n or "¼" in n) else (SERIES[0] if "½" in n else MUTED)
        for n in names
    ]
    for yi, val, col in zip(y, dd95, cols, strict=True):
        a2.hlines(yi, 0.0, val, color=MUTED, lw=0.9, alpha=0.45)
        a2.plot(val, yi, "o", color=col, ms=6.0)
        a2.annotate(f"{val:.0f}%", (val, yi), xytext=(7, 0), textcoords="offset points",
                    color=INK, fontsize=8.1, va="center")
    clean_categorical_y(a2, [""] * len(names))
    a2.set_xlim(0, 114)
    a2.set_xticks([0, 25, 50, 75, 100])
    a2.xaxis.set_major_formatter(plt.FuncFormatter(fmt_pct))
    range_frame(a2, (0, 100))
    a2.set_ylim(-0.65, len(names) - 0.05)
    a2.set_xlabel("95th-percentile max drawdown (closing replays)", color=INK, fontsize=8.8)

    save(
        fig,
        "real_drawdowns.png",
        "Boyd's 10% bound holds under exact p (7.7%) but breaks under estimation error (25%)",
        "2,000 seven-season replays: left checks Pr(inf W_t < 0.7) at exact vs closing odds; "
        "right shows worst-case 95th-pct DD",
    )
