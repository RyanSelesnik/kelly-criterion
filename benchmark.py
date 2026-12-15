"""Benchmark betting strategies on Premier League odds, following
Uhrin, Sourek, Hubacek and Zelezny (2021), "Optimal sports betting
strategies in practice: an experimental review" (arXiv:2107.08827).

- Each matchday is one portfolio: every match on that date with a
  positive-value outcome is bet jointly. Joint outcomes are enumerated
  (3^k for k matches) with probabilities from independent matches.
- Probabilities: Pinnacle pre-match, margin removed. Odds: Bet365 pre-match.
- Strategies (their Table 1): Kelly, fractional Kelly, max Sharpe,
  fractional max Sharpe, drawdown-constrained Kelly (Busseti, Ryu, Boyd),
  and distributionally robust Kelly (box set |p - p_hat| <= eta * p_hat).
- Hyperparameters: grid search on 2019/20 to 2021/22, maximising median
  final wealth subject to the 5th percentile staying above 0.9, as in the
  paper. Then a single evaluation on 2022/23 to 2024/25.
- Evaluation: 1,000 runs, each dropping a random 10% of matchdays and
  shuffling their order.
"""

import itertools
import warnings

import cvxpy as cp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from backtest import INK, MUTED, OUT, OUTCOMES, SERIES, TEST, TRAIN, load, range_frame, tufte

warnings.filterwarnings("ignore")
RUNS = 1000


def matchdays(df: pd.DataFrame) -> list[dict]:
    """Group value bets by date into joint-outcome portfolios."""
    inv = np.column_stack([1 / df[f"PS{o}"] for o in OUTCOMES])
    p = inv / inv.sum(axis=1, keepdims=True)
    odds = np.column_stack([df[f"B365{o}"] for o in OUTCOMES])
    result = df["FTR"].map({"H": 0, "D": 1, "A": 2}).to_numpy()
    has_value = (p * odds > 1).any(axis=1)
    days = []
    for _, idx in df[has_value].groupby("Date").indices.items():
        idx = df[has_value].index[idx]
        k = len(idx)
        joint = np.array(list(itertools.product(range(3), repeat=k)))  # (3^k, k)
        pj = np.prod(p[idx][np.arange(k), joint], axis=1)               # joint probs
        # R[s, j]: payoff per unit on asset j (k*3 outcomes, then cash) in state s
        R = np.zeros((len(joint), 3 * k + 1))
        for m in range(k):
            R[np.arange(len(joint)), 3 * m + joint[:, m]] = odds[idx[m], joint[:, m]]
        R[:, -1] = 1.0
        realised = int(np.flatnonzero((joint == result[idx]).all(axis=1))[0])
        days.append({"p": pj, "R": R, "realised": realised})
    return days


def kelly(day, frac=1.0, lam=None, eta=None):
    p, R = day["p"], day["R"]
    n = R.shape[1]
    b = cp.Variable(n, nonneg=True)
    logw = cp.log(R @ b)
    cons = [cp.sum(b) == 1]
    if lam is not None:   # drawdown constraint, Busseti, Ryu, Boyd (2016)
        cons.append(cp.log_sum_exp(np.log(p) - lam * logw) <= 0)
    if eta is None:
        obj = p @ logw
    else:                 # robust: min over box, dual of the inner LP
        lo, hi = np.clip(p * (1 - eta), 0, 1), np.clip(p * (1 + eta), 0, 1)
        nu, y, z = cp.Variable(), cp.Variable(len(p), nonneg=True), cp.Variable(len(p), nonneg=True)
        cons.append(nu + y - z <= logw)
        obj = nu + lo @ y - hi @ z
    cp.Problem(cp.Maximize(obj), cons).solve(solver=cp.CLARABEL)
    if b.value is None:
        return np.r_[np.zeros(n - 1), 1.0]
    w = np.clip(b.value, 0, None)
    w /= w.sum()
    return np.r_[frac * w[:-1], 1 - frac * w[:-1].sum()]


def max_sharpe(day, frac=1.0):
    p, R = day["p"], day["R"][:, :-1]
    mu = p @ R - 1
    if mu.max() <= 0:
        return np.r_[np.zeros(R.shape[1]), 1.0]
    rho = R - 1
    cov = (rho - mu).T @ np.diag(p) @ (rho - mu) + 1e-9 * np.eye(len(mu))
    y = cp.Variable(len(mu), nonneg=True)
    cp.Problem(cp.Minimize(cp.quad_form(y, cov)), [mu @ y == 1]).solve(solver=cp.CLARABEL)
    w = np.clip(y.value, 0, None)
    w /= w.sum()
    return np.r_[frac * w, 1 - frac * w.sum()]


STRATEGIES = {
    "Kelly": (kelly, [{}]),
    "Fractional Kelly": (kelly, [{"frac": f} for f in (0.05, 0.1, 0.2, 0.3, 0.5)]),
    "Max Sharpe": (max_sharpe, [{}]),
    "Fractional max Sharpe": (max_sharpe, [{"frac": f} for f in (0.01, 0.02, 0.05, 0.1)]),
    "Drawdown Kelly (Boyd)": (kelly, [{"lam": np.log(0.1) / np.log(a)} for a in (0.5, 0.7, 0.8, 0.9)]),
    "Robust Kelly": (kelly, [{"eta": e} for e in (0.01, 0.02, 0.05, 0.1)]),
}


def day_factors(days, fn, params) -> np.ndarray:
    """Wealth multiplier realised on each matchday."""
    return np.array([d["R"][d["realised"]] @ fn(d, **params) for d in days])


def resample(factors: np.ndarray, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    finals, mins = [], []
    keep = int(round(0.9 * len(factors)))
    for _ in range(RUNS):
        f = rng.permutation(factors)[:keep]
        path = np.cumprod(np.r_[1.0, f])
        finals.append(path[-1])
        mins.append(path.min())
    finals, mins = np.array(finals), np.array(mins)
    return {"median": np.median(finals), "mean": finals.mean(),
            "q05": np.percentile(finals, 5), "q95": np.percentile(finals, 95), "ruin": np.mean(mins < 1e-4),
            "worst_min": np.median(mins)}


def plot(table: pd.DataFrame) -> None:
    t = table.sort_values("median").reset_index(drop=True)
    y = np.arange(len(t))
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
    ax.set_yticks(y)
    ax.set_yticklabels([f"{s}  ({c})" if c != "-" else s
                        for s, c in zip(t["strategy"], t["setting"])])
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0.75, 1.2)
    alive = t[t["ruin"] < 0.5]
    range_frame(ax, [alive["q05"].min(), alive["q95"].max()], [0, len(t) - 1])
    ax.set_xlabel("Final bankroll: median and 5th to 95th percentile of 1,000 runs",
                  color=INK, fontsize=9)
    fig.text(0.015, 0.95, "Kelly variants survive, max Sharpe goes bankrupt",
             fontsize=11, color=INK)
    fig.text(0.015, 0.905, "Out of sample, 2022/23 to 2024/25, matchday portfolios at "
             "Bet365 odds, settings tuned in sample", fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(OUT / "benchmark_strategies.png", facecolor="white")
    plt.close(fig)


def main() -> None:
    train, test = matchdays(load(TRAIN)), matchdays(load(TEST))
    print(f"Matchdays with value bets: train {len(train)}, test {len(test)}")
    rows = []
    for name, (fn, grid) in STRATEGIES.items():
        scored = []
        for params in grid:
            r = resample(day_factors(train, fn, params))
            scored.append((r["q05"] > 0.9, r["median"], params))
        ok = [s for s in scored if s[0]] or scored
        best = max(ok, key=lambda s: s[1])[2]
        r = resample(day_factors(test, fn, best))
        label = {"frac": lambda v: f"{v:g}×",
                 "lam": lambda v: f"α = {np.exp(np.log(0.1) / v):.1f}",
                 "eta": lambda v: f"η = {v:g}"}
        label = ", ".join(label[k](v) for k, v in best.items()) or "-"
        rows.append({"strategy": name, "setting": label, **r})
        print(f"  {name}: {label}")
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "benchmark_out_of_sample.csv", index=False)
    plot(table)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
