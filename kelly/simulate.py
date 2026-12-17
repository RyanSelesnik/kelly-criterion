"""Kelly on a coin with a known edge: four lessons before touching real data.

The bet: win probability p = 0.55 at decimal odds 2.0 (an even-money bet with a
10% edge). The Kelly stake is f* = (p * o - 1) / (o - 1) = 10% of the bankroll.

1. Growth is a hill: it peaks at f*, falls to zero near 2 f*, and goes negative after.
2. Full Kelly grows fastest in the long run but swings hard; half Kelly gives up
   a quarter of the growth for much less risk.
3. If your probability is noisy, full Kelly overbets on average: a fraction of
   Kelly earns more than full Kelly.
4. Bets that settle at the same time cannot each get the single-bet stake: the
   joint stake is one convex problem, and the solution trims every bet as their
   number grows.

Run with `uv run python -m kelly.simulate`. Writes four figures to outputs/.
"""

import itertools

import matplotlib.pyplot as plt
import numpy as np

from kelly.plots import INK, MUTED, SERIES, figure, fmt_mult, fmt_pct, range_frame, save
from kelly.sizing import kelly, kelly_fraction

P, ODDS = 0.55, 2.0
F_STAR = float(kelly_fraction(np.array(P), np.array(ODDS)))


def growth(stake: np.ndarray, p: float = P, odds: float = ODDS) -> np.ndarray:
    """Expected log growth per bet: p * log(1 + f*(o-1)) + (1-p) * log(1-f)."""
    f = np.asarray(stake, dtype=float)
    return p * np.log1p(f * (odds - 1.0)) + (1.0 - p) * np.log1p(-f)


def simulate_growth_curve() -> None:
    f = np.linspace(0.0, 0.3, 301)
    g = 100 * growth(f)
    fig, ax = figure()
    ax.axhline(0.0, color=MUTED, lw=0.6, ls=(0, (2, 3)))
    ax.plot(100 * f, g, color=SERIES[0], lw=1.6)
    points = ((0.5, "½ Kelly", (-4, 12)), (1.0, "Kelly", (6, 8)), (2.0, "2× Kelly", (6, 6)))
    for mult, label, offset in points:
        x = mult * F_STAR
        y = 100 * float(growth(x))
        ax.plot(100 * x, y, "o", color=INK, ms=4.2)
        ax.annotate(f"{label}\n{y:+.2f}% per bet", (100 * x, y),
                    textcoords="offset points", xytext=offset, fontsize=8, color=INK)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(fmt_pct))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: fmt_pct(v, signed=True)))
    range_frame(ax, (0.0, 30.0), (float(g.min()), float(g.max())))
    ax.set_xlabel("Stake (% of bankroll)", color=INK, fontsize=8.8)
    ax.set_ylabel("Expected log growth per bet", color=INK, fontsize=8.8)
    save(
        fig,
        "sim_growth_curve.png",
        "Growth peaks at the Kelly stake and turns negative past twice it",
        f"One bet at a time, win probability {P:.0%} at odds {ODDS:.1f} (10% edge); "
        f"Kelly stake {F_STAR:.0%}",
    )
    print(
        f"Kelly stake f* = {F_STAR:.1%}; growth per bet: "
        + ", ".join(f"{m:g}x -> {growth(m * F_STAR):+.4%}" for m in (0.5, 1.0, 2.0, 3.0))
    )


def simulate_wealth_paths(n_bets: int = 1000, n_paths: int = 5000, seed: int = 1) -> None:
    """Three aligned small multiples (no muddy overlapping bands)."""
    rng = np.random.default_rng(seed)
    wins = rng.random((n_paths, n_bets)) < P
    fig, axes = figure(ncols=3, width=10.4, height=3.8, sharey=True)
    x = np.arange(0, n_bets + 1, 20)
    print(f"\n{n_bets} bets, {n_paths} simulated bankrolls:")

    specs = (
        (0.5, "½ Kelly (5%)", SERIES[0]),
        (1.0, "Full Kelly (10%)", SERIES[1]),
        (2.0, "2× Kelly (20%)", SERIES[2]),
    )
    for idx, (ax, (mult, title, color)) in enumerate(zip(axes, specs, strict=True)):
        f = mult * F_STAR
        logw = np.cumsum(np.where(wins, np.log1p(f * (ODDS - 1.0)), np.log1p(-f)), axis=1)
        w = np.exp(np.c_[np.zeros(n_paths), logw])
        med = float(np.median(w[:, -1]))
        p_half = float(np.mean(w.min(axis=1) < 0.5))
        lo, hi = np.percentile(w[:, x], [10, 90], axis=0)
        typical = np.exp(np.c_[np.zeros(n_paths), logw].mean(axis=0))[x]

        ax.axhline(1.0, color=MUTED, lw=0.6, ls=(0, (2, 3)))
        ax.fill_between(x, lo, hi, color=color, alpha=0.14, lw=0)
        ax.plot(x, lo, color=color, lw=0.6, ls=":", alpha=0.7)
        ax.plot(x, hi, color=color, lw=0.6, ls=":", alpha=0.7)
        ax.plot(x, typical, color=color, lw=1.6)
        ax.set_title(title, fontsize=9.2, color=color, loc="left", pad=6)
        ax.text(
            0.03, 0.06, f"median {med:.1f}×\never < ½: {p_half:.0%}",
            transform=ax.transAxes, fontsize=7.8, color=INK, va="bottom",
        )
        ax.set_yscale("log")
        ax.set_xticks([0, 500, 1000])
        range_frame(ax, (0, n_bets), (1e-3, 1e4))
        ax.set_xlabel("Bet number", color=INK, fontsize=8.4)
        if idx > 0:
            ax.spines["left"].set_visible(False)
            ax.tick_params(axis="y", length=0)
        print(
            f"  {mult:g}x Kelly: median final {med:10.1f}, "
            f"P(end below start) {np.mean(w[:, -1] < 1):5.1%}, "
            f"P(ever below half the start) {p_half:5.1%}"
        )

    ticks = [0.001, 0.1, 1.0, 100.0, 10_000.0]
    axes[0].set_yticks(ticks, [fmt_mult(t) for t in ticks])
    axes[0].minorticks_off()
    axes[0].set_ylim(3e-4, 2e4)
    axes[0].set_ylabel("Bankroll (log scale, start = 1×)", color=INK, fontsize=8.6)
    save(
        fig,
        "sim_wealth_paths.png",
        "Half Kelly is smoother; twice Kelly goes nowhere despite a real 10% edge",
        "Geometric mean (solid) with 10th–90th percentile band across "
        "5,000 simulated runs of 1,000 bets",
    )


def simulate_estimation_error(n_draws: int = 200_000, seed: int = 2) -> None:
    """Bet Kelly on a noisy estimate p_hat ~ N(p, sd), scaled by a multiplier."""
    rng = np.random.default_rng(seed)
    mults = np.linspace(0.0, 1.5, 61)
    fig, ax = figure()
    ax.axhline(0.0, color=MUTED, lw=0.6, ls=(0, (2, 3)))
    print("\nNoisy probability estimates (true p = 0.55):")

    all_g = []
    for color, sd, dy in zip(SERIES[:3], (0.0, 0.03, 0.05), (9, -14, -14), strict=True):
        p_hat = np.clip(P + sd * rng.standard_normal(n_draws), 0.0, 1.0)
        stake = kelly_fraction(p_hat, ODDS)
        g = 100 * np.array([growth(np.clip(c * stake, 0.0, 0.999)).mean() for c in mults])
        all_g.append(g)
        best = float(mults[g.argmax()])
        ax.plot(mults, g, color=color, lw=1.5)
        ax.plot(
            best, g.max(), "o", color=color, ms=4.8, markeredgecolor="white", markeredgewidth=0.7
        )
        ax.annotate(f"peak {best:.2f}×", (best, g.max()), xytext=(0, dy),
                    textcoords="offset points", color=color, fontsize=7.8, ha="center")
        ax.text(1.52, g[-1], f"error sd {sd:.0%}", color=color, fontsize=8.2, va="center")
        print(
            f"  sd {sd:.0%}: best multiplier {best:.2f}x Kelly, "
            f"growth at 1x {g[np.argmin(abs(mults - 1))]:+.4f}% vs best {g.max():+.4f}%"
        )

    ax.set_xlim(-0.02, 1.72)
    ax.set_xticks([0.0, 0.5, 1.0, 1.5])
    ax.xaxis.set_major_formatter(plt.FuncFormatter(fmt_mult))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: fmt_pct(v, signed=True)))
    flat_g = np.concatenate(all_g)
    range_frame(ax, (0.0, 1.5), (float(flat_g.min()), float(flat_g.max())))
    ax.set_xlabel("Multiplier on estimated Kelly stake", color=INK, fontsize=8.8)
    ax.set_ylabel("Expected log growth per bet", color=INK, fontsize=8.8)
    save(
        fig,
        "sim_estimation_error.png",
        "The noisier your probability, the smaller the fraction of Kelly you should bet",
        "True win probability 55% at odds 2.0; stakes sized from a noisy estimate of p",
    )


def simulate_simultaneous(max_bets: int = 12) -> None:
    """k independent copies of the bet settle at once: closed form vs joint convex Kelly."""
    ks = np.arange(1, max_bets + 1)
    joint_stake, joint_g, naive_g = [], [], []
    for k in ks:
        states = np.array(list(itertools.product((0, 1), repeat=k)))
        wins = states.sum(axis=1)
        p_s = P ** wins * (1 - P) ** (k - wins)
        payoffs = np.c_[np.where(states == 1, ODDS, 0.0), np.ones(len(states))]
        b = kelly(p_s, payoffs)
        joint_stake.append(b[:-1].mean())
        joint_g.append(p_s @ np.log(payoffs @ b))
        naive = min(k * F_STAR, 0.999)
        b_naive = np.r_[np.full(k, naive / k), 1.0 - naive]
        naive_g.append(p_s @ np.log(np.clip(payoffs @ b_naive, 1e-12, None)))

    joint_stake_arr = np.array(joint_stake)
    fig, (a1, a2) = figure(ncols=2, width=9.2)
    for ax, y_naive, y_joint, ylabel in (
        (a1, np.full(len(ks), 100 * F_STAR), 100 * joint_stake_arr, "Stake per bet"),
        (a2, 100 * ks * F_STAR, 100 * ks * joint_stake_arr, "Total bankroll staked"),
    ):
        ax.plot(ks, y_naive, color=SERIES[1], lw=1.4)
        ax.plot(ks, y_joint, color=SERIES[0], lw=1.5, marker="o", ms=3.5)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(fmt_pct))
        ylo = float(min(y_naive.min(), y_joint.min()))
        yhi = float(max(y_naive.max(), y_joint.max()))
        range_frame(ax, (1, max_bets), (ylo, yhi))
        ax.set_xlabel("Bets settling at the same time", color=INK, fontsize=8.8)
        ax.set_ylabel(ylabel, color=INK, fontsize=8.8)

    a1.set_yticks([8.25, 8.75, 9.25, 9.75, 10.0])
    a1.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}%"))
    a1.annotate("single-bet formula", (ks[0], 100 * F_STAR), xytext=(0, 6),
                textcoords="offset points", color=SERIES[1], fontsize=8)
    a1.annotate("joint convex Kelly", (ks[-1], 100 * joint_stake_arr[-1]), xytext=(-6, 0),
                textcoords="offset points", color=SERIES[0], fontsize=8, ha="right", va="center")
    a2.axhline(100.0, color=MUTED, lw=0.6, ls=(0, (2, 3)))
    a2.text(ks[0], 101.5, "whole bankroll (100%)", color=MUTED, fontsize=8, va="bottom")
    save(
        fig,
        "sim_simultaneous.png",
        "Bets that settle together need one joint stake: the optimiser trims each bet",
        "k independent bets (55% at odds 2.0) settle together; "
        "solved exactly over all 2^k outcomes",
    )
    print("\nSimultaneous bets (stake per bet / growth per round):")
    for k in (1, 2, 5, 10, 12):
        i = k - 1
        print(
            f"  k={k:2d}: joint {joint_stake_arr[i]:.1%} / {joint_g[i]:+.3%}   "
            f"single-bet formula {F_STAR:.1%} / {naive_g[i]:+.3%}"
        )


def main() -> None:
    simulate_growth_curve()
    simulate_wealth_paths()
    simulate_estimation_error()
    simulate_simultaneous()


if __name__ == "__main__":
    main()
