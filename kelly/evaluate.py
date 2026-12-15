"""Score bets and simulate bankrolls."""

import numpy as np

from kelly.data import payoffs


def bootstrap_ci(x: np.ndarray, n: int = 10_000, seed: int = 0) -> tuple[float, float]:
    """95% bootstrap interval for the mean of x."""
    rng = np.random.default_rng(seed)
    batch = max(1, 2_000_000 // max(len(x), 1))  # keep memory to about 16 MB
    means = np.concatenate([rng.choice(x, size=(min(batch, n - i), len(x))).mean(axis=1)
                            for i in range(0, n, batch)])
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def value_bets(m: dict, min_ev: float = 0.0) -> dict:
    """Every outcome with expected value above min_ev, scored at flat stakes."""
    rows, cols = np.nonzero(m["p"] * m["odds"] > 1 + min_ev)
    odds = m["odds"][rows, cols]
    return {
        "returns": np.where(m["result"][rows] == cols, odds - 1, -1.0),
        "clv": m["p_close"][rows, cols] * odds - 1,
        "ev": m["p"][rows, cols] * odds - 1,
    }


def summarise(path: np.ndarray, bets: int) -> dict:
    return {"path": path, "bets": bets, "final": path[-1],
            "growth": np.log(path[-1]) / (len(path) - 1),
            "drawdown": 1 - (path / np.maximum.accumulate(path)).min()}


def simulate(m: dict, sizer, min_ev: float = 0.0) -> dict:
    """Bet match by match with sizer(p, R) and track the bankroll.

    Outcomes with expected value at or below min_ev cannot be bet: their
    payoff is set to zero, so the sizer leaves them alone.
    """
    wealth, path, bets = 1.0, [1.0], 0
    for p, odds, r in zip(m["p"], m["odds"], m["result"]):
        ok = p * odds > 1 + min_ev
        if ok.any():
            R = payoffs(np.where(ok, odds, 0.0))
            b = sizer(p, R)
            if b[:-1].sum() > 0:
                bets += 1
                wealth *= R[r] @ b
        path.append(wealth)
    return summarise(np.array(path), bets)


def resample(factors: np.ndarray, runs: int = 1000, keep: float = 0.9,
             seed: int = 0) -> dict:
    """Final bankrolls over runs that shuffle the days and drop 1 - keep of them."""
    rng = np.random.default_rng(seed)
    n = int(round(keep * len(factors)))
    finals, mins = np.empty(runs), np.empty(runs)
    for i in range(runs):
        path = np.cumprod(np.r_[1.0, rng.permutation(factors)[:n]])
        finals[i], mins[i] = path[-1], path.min()
    return {"median": np.median(finals), "mean": finals.mean(),
            "q05": np.percentile(finals, 5), "q95": np.percentile(finals, 95),
            "ruin": np.mean(mins < 1e-4)}
