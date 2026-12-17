"""Kelly sizing on real football odds: Pinnacle's price as truth, Bet365 as the market.

Nothing is fitted. For every match we take Pinnacle's pre-match 1X2 odds,
remove the margin (Power method), and treat the result as the fair outcome
probabilities. Whenever Bet365 offers odds above that fair price (p * o > 1)
we have a value bet. All value bets on the same date are sized jointly.

Pinnacle's closing odds only score bets: closing line value (CLV) measures
edge with far less noise than realised profit, and 2,000 replays redrawn from
closing probabilities separate edge from luck.

Run with `uv run python -m kelly.backtest`.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from kelly.data import OUT, SEASONS, Matches, load, matches
from kelly.plots import (
    plot_real_bankroll,
    plot_real_drawdowns,
    plot_real_edge,
    plot_real_replays,
    plot_real_same_day,
)
from kelly.sizing import kelly, kelly_fraction, risk_kelly, scale, scenarios

STRATEGIES: tuple[str, ...] = (
    "Flat 1% per bet",
    "Single-bet formula, full Kelly",
    "Joint Kelly, full",
    "Joint Kelly, ½",
    "Joint Kelly, ¼",
    "Risk-constrained Kelly",
)


@dataclass
class StrategyTracker:
    """Tracks realised daily multipliers and Monte Carlo replay paths for one sizing rule."""

    runs: int
    realised: list[float] = field(default_factory=list)
    close_log: np.ndarray = field(init=False)
    close_min: np.ndarray = field(init=False)
    close_peak: np.ndarray = field(init=False)
    close_dd: np.ndarray = field(init=False)
    exact_log: np.ndarray = field(init=False)
    exact_min: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.close_log = np.zeros(self.runs)
        self.close_min = np.zeros(self.runs)
        self.close_peak = np.zeros(self.runs)
        self.close_dd = np.zeros(self.runs)
        self.exact_log = np.zeros(self.runs)
        self.exact_min = np.zeros(self.runs)

    def update(self, actual: float, close_mults: np.ndarray, exact_mults: np.ndarray) -> None:
        self.realised.append(actual)
        self.close_log += np.log(np.clip(close_mults, 1e-12, None))
        self.close_min = np.minimum(self.close_min, self.close_log)
        self.close_peak = np.maximum(self.close_peak, self.close_log)
        drawdown = 1.0 - np.exp(self.close_log - self.close_peak)
        self.close_dd = np.maximum(self.close_dd, drawdown)
        self.exact_log += np.log(np.clip(exact_mults, 1e-12, None))
        self.exact_min = np.minimum(self.exact_min, self.exact_log)

    def summary(self, years: float) -> dict:
        path = np.cumprod(np.r_[1.0, self.realised])
        close_final = np.exp(self.close_log)
        return {
            "final": float(path[-1]),
            "per_year": float(path[-1] ** (1.0 / years) - 1.0),
            "max_drawdown": float(1.0 - (path / np.maximum.accumulate(path)).min()),
            "close_median": float(np.median(close_final)),
            "close_q05": float(np.percentile(close_final, 5)),
            "close_q95": float(np.percentile(close_final, 95)),
            "close_p_loss": float(np.mean(close_final < 1.0)),
            "close_p_below_07": float(np.mean(np.exp(self.close_min) < 0.7)),
            "close_dd_q95": float(np.percentile(self.close_dd, 95)),
            "exact_p_below_07": float(np.mean(np.exp(self.exact_min) < 0.7)),
            "path": path,
        }


def clustered_ci(
    values: np.ndarray, groups: np.ndarray, n_boot: int = 5000, seed: int = 0
) -> tuple[float, float]:
    """95% bootstrap interval for the mean, resampling whole matchdays with replacement."""
    rng = np.random.default_rng(seed)
    codes, unique = pd.factorize(groups)
    sums = np.bincount(codes, weights=values)
    counts = np.bincount(codes)
    idx = rng.integers(0, len(unique), size=(n_boot, len(unique)))
    means = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def value_bets(data: Matches) -> pd.DataFrame:
    """Every outcome where Bet365's odds beat Pinnacle's fair price, scored at flat stakes."""
    rows, cols = np.nonzero(data.p * data.odds > 1.0)
    odds = data.odds[rows, cols]
    return pd.DataFrame({
        "match": rows,
        "date": data.date[rows],
        "season": data.season[rows],
        "odds": odds,
        "ev": data.p[rows, cols] * odds - 1.0,
        "clv": data.p_close[rows, cols] * odds - 1.0,
        "ret": np.where(data.result[rows] == cols, odds - 1.0, -1.0),
    })


def edge_table(bets: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for season, group in [*bets.groupby("season"), ("All", bets)]:
        clv_lo, clv_hi = clustered_ci(group["clv"].to_numpy(), group["date"].to_numpy())
        roi_lo, roi_hi = clustered_ci(group["ret"].to_numpy(), group["date"].to_numpy())
        rows.append({
            "season": season,
            "bets": len(group),
            "avg_odds": group["odds"].mean(),
            "ev": group["ev"].mean(),
            "clv": group["clv"].mean(),
            "clv_lo": clv_lo,
            "clv_hi": clv_hi,
            "roi": group["ret"].mean(),
            "roi_lo": roi_lo,
            "roi_hi": roi_hi,
        })
    return pd.DataFrame(rows)


def pair_correlation(
    bets: pd.DataFrame, col: str, group: str, exclude: str | None = None
) -> tuple[float, int]:
    """Intraclass pair correlation of `col` within `group`, optionally excluding `exclude`."""
    z = (bets[col] - bets[col].mean()) / bets[col].std(ddof=0)

    def cross_stats(key: str) -> tuple[float, int]:
        grouped = z.groupby(bets[key])
        num = float(((grouped.sum() ** 2 - (z ** 2).groupby(bets[key]).sum()) / 2).sum())
        n_pairs = int((grouped.size() * (grouped.size() - 1) / 2).sum())
        return num, n_pairs

    num, n_pairs = cross_stats(group)
    if exclude is not None:
        num_ex, n_ex = cross_stats(exclude)
        num, n_pairs = num - num_ex, n_pairs - n_ex
    return num / n_pairs, n_pairs


def same_day_diagnostics(bets: pd.DataFrame) -> list[dict]:
    """Compute across-match vs within-match correlations and day-clustered CI widening."""
    rows = []
    for col, label in (("ret", "Realised return"), ("clv", "Closing line value")):
        r_day, n_day = pair_correlation(bets, col, "date", exclude="match")
        r_match, n_match = pair_correlation(bets, col, "match")
        values = bets[col].to_numpy()
        iid_width = 2 * 1.96 * values.std() / np.sqrt(len(values))
        lo, hi = clustered_ci(values, bets["date"].to_numpy())
        rows.append({
            "label": label,
            "r_day": r_day,
            "n_day": n_day,
            "r_match": r_match,
            "n_match": n_match,
            "ci_widen": (hi - lo) / iid_width - 1.0,
        })
    return rows


def _draw_payoffs(
    rng: np.random.Generator,
    probs: np.ndarray,
    odds: np.ndarray,
    match_idx: np.ndarray,
    outcomes: np.ndarray,
    runs: int,
) -> np.ndarray:
    """Draw `runs` independent matchday outcome tables and return payoff rows (runs, m + 1)."""
    u = rng.random((runs, len(probs)))
    cdf = np.cumsum(probs, axis=1)
    drawn = (u > cdf[:, 0]).astype(int) + (u > cdf[:, 1]).astype(int)
    won = drawn[:, match_idx] == outcomes
    return np.c_[np.where(won, odds[match_idx, outcomes], 0.0), np.ones(runs)]


def run_strategies(
    data: Matches, runs: int = 2000, seed: int = 0
) -> tuple[dict[str, StrategyTracker], np.ndarray, np.ndarray]:
    """Size every betting day under each rule and settle actual + simulated replays."""
    value_mask = data.p * data.odds > 1.0
    has_bet = value_mask.any(axis=1)
    bet_dates = pd.unique(data.date[has_bet])

    rng_close = np.random.default_rng(seed)
    rng_exact = np.random.default_rng(seed + 1)
    trackers = {name: StrategyTracker(runs=runs) for name in STRATEGIES}
    joint_stakes: list[float] = []

    for dt in bet_dates:
        idx = np.flatnonzero((data.date == dt) & has_bet)
        day_p, day_odds, day_mask = data.p[idx], data.odds[idx], value_mask[idx]
        day = scenarios(day_p, day_odds, day_mask, seed=int(pd.Timestamp(dt).value % 2**32))
        n_bets = len(day.active)

        b_joint = kelly(day.probs, day.payoffs)
        single = np.array([kelly_fraction(day_p[j, o], day_odds[j, o]) for j, o in day.active])
        single *= min(1.0, 0.999 / single.sum())
        flat = np.full(n_bets, min(0.01, 0.99 / n_bets))

        allocations = (
            np.r_[flat, 1.0 - flat.sum()],
            np.r_[single, 1.0 - single.sum()],
            b_joint,
            scale(b_joint, 0.5),
            scale(b_joint, 0.25),
            risk_kelly(day.probs, day.payoffs),
        )
        joint_stakes.extend(b_joint[:-1][b_joint[:-1] > 0.0])

        match_idx = np.array([j for j, _ in day.active])
        outcomes = np.array([o for _, o in day.active])
        won = data.result[idx][match_idx] == outcomes
        actual_pay = np.r_[np.where(won, day_odds[match_idx, outcomes], 0.0), 1.0]
        close_pay = _draw_payoffs(
            rng_close, data.p_close[idx], day_odds, match_idx, outcomes, runs
        )
        exact_pay = _draw_payoffs(rng_exact, day_p, day_odds, match_idx, outcomes, runs)

        for name, weights in zip(STRATEGIES, allocations, strict=True):
            trackers[name].update(
                float(actual_pay @ weights), close_pay @ weights, exact_pay @ weights
            )

    return trackers, np.array(joint_stakes), bet_dates


def main() -> None:
    data = matches(load())
    years = float(len(SEASONS))
    bets = value_bets(data)
    print(f"{len(data.result)} matches, {len(bets)} value bets at Bet365 "
          f"({len(bets) / len(data.result):.1%} of matches)\n")

    table = edge_table(bets)
    print("Edge at flat stakes (CLV = expected return if Pinnacle's closing price is truth):")
    print(table.round(4).to_string(index=False))

    diag = same_day_diagnostics(bets)
    print("\nSame-day check: " + "; ".join(
        f"{d['label']} corr {d['r_day']:+.4f} across matches, {d['r_match']:+.2f} within a match, "
        f"interval {d['ci_widen']:+.0%} wider"
        for d in diag
    ))

    trackers, stakes, bet_dates = run_strategies(data)
    print(f"\nFull joint Kelly stake per bet: median {np.median(stakes):.2%}, "
          f"90th percentile {np.percentile(stakes, 90):.2%}, max {stakes.max():.2%}")

    results = {name: tracker.summary(years) for name, tracker in trackers.items()}
    summary = pd.DataFrame([
        {"strategy": name, **{k: v for k, v in stats.items() if k != "path"}}
        for name, stats in results.items()
    ])
    print(f"\nBankroll over {int(years)} seasons ({len(bet_dates)} betting days):")
    print(summary.round(3).to_string(index=False))

    OUT.mkdir(exist_ok=True)
    summary.to_csv(OUT / "real_sizing.csv", index=False)
    table.to_csv(OUT / "real_edge.csv", index=False)

    plot_real_edge(table)
    plot_real_same_day(diag)
    plot_real_bankroll(results, bet_dates)
    plot_real_replays(results)
    plot_real_drawdowns(results)


if __name__ == "__main__":
    main()
