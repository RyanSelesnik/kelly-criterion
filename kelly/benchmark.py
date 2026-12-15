"""Benchmark seven betting strategies, following Uhrin, Sourek, Hubacek and
Zelezny (2021), "Optimal sports betting strategies in practice: an
experimental review" (arXiv:2107.08827).

- Probabilities use Power devigging (Clarke, Kovalchik and Ingram, 2017).
- Each matchday is one exact 3^k portfolio over the joint outcomes of its matches.
- Each strategy's setting is tuned in sample, maximising median final wealth
  while the 5th percentile stays above 0.9, as in the paper.
- Evaluated once out of sample over 1,000 runs, each shuffling the matchdays
  and dropping a random 10% of them.

Run with `uv run python -m kelly.benchmark`.
"""

import warnings

import numpy as np
import pandas as pd

from kelly.data import OUT, TEST, TRAIN, load, matchdays, matches
from kelly.evaluate import resample
from kelly.plots import plot_benchmark
from kelly.sizing import (
    fractional, kelly, kl_robust_kelly, max_sharpe, risk_kelly, robust_kelly,
)

warnings.filterwarnings("ignore")


def robust(eta: float):
    """Robust Kelly with a relative box |p - p_hat| <= eta * p_hat."""
    return lambda p, R: robust_kelly(p, R, np.clip(p * (1.0 - eta), 0.0, 1.0),
                                     np.clip(p * (1.0 + eta), 0.0, 1.0))


def kl_robust(delta: float):
    """KL-divergence distributionally robust Kelly (Sun and Boyd, 2018)."""
    return lambda p, R: kl_robust_kelly(p, R, delta=delta)


def drawdown(alpha: float):
    return lambda p, R: risk_kelly(p, R, alpha=alpha, beta=0.1)


STRATEGIES = {
    "Kelly": {"-": kelly},
    "Fractional Kelly": {f"{f:g}x": fractional(kelly, f) for f in (0.05, 0.1, 0.2, 0.3, 0.5)},
    "Max Sharpe": {"-": max_sharpe},
    "Fractional max Sharpe": {f"{f:g}x": fractional(max_sharpe, f) for f in (0.01, 0.02, 0.05, 0.1)},
    "Drawdown Kelly (Boyd)": {f"alpha={a:g}": drawdown(a) for a in (0.5, 0.7, 0.8, 0.9)},
    "Box robust Kelly": {f"eta={e:g}": robust(e) for e in (0.01, 0.02, 0.05, 0.1)},
    "KL robust Kelly": {f"delta={d:g}": kl_robust(d) for d in (1e-4, 3e-4, 1e-3, 3e-3)},
}


def day_factors(days: list[dict], sizer) -> np.ndarray:
    """Bankroll multiplier realised on each matchday."""
    return np.array([d["R"][d["realised"]] @ sizer(d["p"], d["R"]) for d in days])


def tune(days: list[dict], settings: dict) -> str:
    scored = {k: resample(day_factors(days, s)) for k, s in settings.items()}
    safe = {k: r for k, r in scored.items() if r["q05"] > 0.9} or scored
    return max(safe, key=lambda k: safe[k]["median"])


def main() -> None:
    OUT.mkdir(exist_ok=True)
    train = matchdays(matches(load(TRAIN), devig="power"))
    test = matchdays(matches(load(TEST), devig="power"))
    print(f"Matchdays with value bets: {len(train)} in sample, {len(test)} out of sample")
    rows = []
    for name, settings in STRATEGIES.items():
        best = tune(train, settings)
        rows.append({"strategy": name, "setting": best,
                     **resample(day_factors(test, settings[best]))})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "benchmark_out_of_sample.csv", index=False)
    print(table.round(3).to_string(index=False))
    plot_benchmark(table)


if __name__ == "__main__":
    main()
