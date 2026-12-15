"""Load football-data.co.uk odds, remove bookmaker margin, and build payoffs.

Probabilities are extracted via the Power method (Clarke, Kovalchik and Ingram,
2017) by default, which accounts for favourite-longshot bias; Shin (1993) and
proportional normalisation are also provided for comparison. Bets are placed at
Bet365 pre-match odds only. Test-set Pinnacle closing odds only score bets
(closing line value) and never choose them.
"""

import itertools
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "outputs"

TRAIN = ["1920", "2021", "2122"]  # in sample, used for fitting and tuning
TEST = ["2223", "2324", "2425"]   # out of sample, never tuned on
OUTCOMES = ["H", "D", "A"]

# football-data.co.uk league codes: England, Scotland, Germany, Italy, Spain,
# France, Netherlands, Belgium, Portugal, Turkey, Greece
LEAGUES = ["E0", "E1", "E2", "E3", "EC", "SC0", "SC1", "SC2", "SC3", "D1", "D2",
           "I1", "I2", "SP1", "SP2", "F1", "F2", "N1", "B1", "P1", "T1", "G1"]


def load(seasons: list[str], leagues: list[str] = ("E0",)) -> pd.DataFrame:
    """Matches with complete, valid odds, in kick-off order.

    Files are data/raw/<league>_<season>.csv; missing files are skipped.
    Rows with missing or non-positive/invalid odds (<= 1.0) are dropped.
    """
    frames = []
    for lg in leagues:
        for s in seasons:
            f = RAW / f"{lg}_{s}.csv"
            if f.exists() and f.stat().st_size:
                part = pd.read_csv(f, encoding="latin-1", on_bad_lines="skip", low_memory=False)
                part = pd.concat([part, pd.DataFrame({"Season": s, "League": lg}, index=part.index)], axis=1)
                frames.append(part)
    df = pd.concat(frames, ignore_index=True)
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, format="mixed")
    odds_cols = [f"{b}{o}" for b in ("PS", "PSC", "B365") for o in OUTCOMES]
    req_cols = odds_cols + ["FTR", "FTHG", "FTAG", "HomeTeam", "AwayTeam"]
    for c in odds_cols:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=[c for c in req_cols if c in df])
    valid = np.ones(len(df), dtype=bool)
    for c in odds_cols:
        if c in df:
            valid &= df[c].to_numpy() > 1.0
    df = df.loc[valid].copy()
    df["Time"] = df["Time"].fillna("00:00")
    return df.sort_values(["Date", "Time", "League"], kind="stable").reset_index(drop=True)


def devig_proportional(odds: np.ndarray) -> np.ndarray:
    """Proportional (multiplicative) margin removal: p_i = (1/o_i) / sum(1/o_j)."""
    inv = 1.0 / np.clip(odds, 1.001, None)
    return inv / inv.sum(axis=1, keepdims=True)


def devig_power(odds: np.ndarray, n_iter: int = 15) -> np.ndarray:
    """Power method (Clarke, Kovalchik and Ingram, 2017): solve sum (1/o_i)^k = 1."""
    inv = 1.0 / np.clip(odds, 1.001, None)
    k = np.ones((len(odds), 1))
    log_inv = np.log(inv)
    for _ in range(n_iter):
        pk = inv ** k
        f = pk.sum(axis=1, keepdims=True) - 1.0
        fp = (pk * log_inv).sum(axis=1, keepdims=True)
        k = k - f / np.where(np.abs(fp) < 1e-12, -1e-12, fp)
    p = inv ** k
    return p / p.sum(axis=1, keepdims=True)


def devig_shin(odds: np.ndarray, n_iter: int = 35) -> np.ndarray:
    """Shin (1993) insider-trading margin removal (Strumbelj, 2014)."""
    q = 1.0 / np.clip(odds, 1.001, None)
    S = q.sum(axis=1, keepdims=True)
    lo = np.zeros((len(odds), 1))
    hi = np.full((len(odds), 1), 0.5)
    for _ in range(n_iter):
        z = 0.5 * (lo + hi)
        p = (np.sqrt(z**2 + 4.0 * (1.0 - z) * (q**2) / S) - z) / (2.0 * (1.0 - z))
        s = p.sum(axis=1, keepdims=True)
        lo = np.where(s > 1.0, z, lo)
        hi = np.where(s <= 1.0, z, hi)
    z = 0.5 * (lo + hi)
    p = (np.sqrt(z**2 + 4.0 * (1.0 - z) * (q**2) / S) - z) / (2.0 * (1.0 - z))
    return p / p.sum(axis=1, keepdims=True)


def devig_2way(o1: np.ndarray, o2: np.ndarray) -> np.ndarray:
    """Power-devigged probability of the first side of a two-way market (AH or O/U)."""
    o1 = pd.to_numeric(pd.Series(o1), errors="coerce").to_numpy(dtype=float)
    o2 = pd.to_numeric(pd.Series(o2), errors="coerce").to_numpy(dtype=float)
    odds = np.column_stack([o1, o2])
    ok = np.isfinite(odds).all(axis=1) & (odds > 1.001).all(axis=1)
    out = np.full(len(odds), np.nan)
    if ok.any():
        out[ok] = devig_power(odds[ok])[:, 0]
    return out


_DEVIG = {
    "power": devig_power,
    "shin": devig_shin,
    "proportional": devig_proportional,
}


def fair_probs(df: pd.DataFrame, prefix: str, method: str = "power") -> np.ndarray:
    """Margin-free probabilities from one bookmaker's 1X2 odds."""
    odds = np.column_stack([pd.to_numeric(df[f"{prefix}{o}"], errors="coerce").to_numpy(dtype=float)
                            for o in OUTCOMES])
    return _DEVIG[method](odds)


def matches(df: pd.DataFrame, devig: str = "power") -> dict[str, np.ndarray]:
    """One row per match: fair probabilities, Bet365 odds, closing probs, and result."""
    return {
        "p": fair_probs(df, "PS", method=devig),
        "p_close": fair_probs(df, "PSC", method=devig),
        "p_prop": fair_probs(df, "PS", method="proportional"),
        "p_close_prop": fair_probs(df, "PSC", method="proportional"),
        "p_close_shin": fair_probs(df, "PSC", method="shin"),
        "odds": np.column_stack([df[f"B365{o}"].to_numpy(dtype=float) for o in OUTCOMES]),
        "result": df["FTR"].map({"H": 0, "D": 1, "A": 2}).to_numpy(),
        "date": df["Date"].to_numpy(),
        "league": df["League"].to_numpy(),
        "season": df["Season"].to_numpy(),
    }


def payoffs(odds: np.ndarray) -> np.ndarray:
    """Payoff matrix R for one match: R[i] @ b is the wealth multiplier if
    outcome i happens, with b = (home, draw, away, cash)."""
    return np.column_stack([np.diag(odds), np.ones(len(odds))])


def matchdays(m: dict[str, np.ndarray], min_ev: float = 0.0) -> list[dict]:
    """Group matches with a value bet by date into one exact 3^k portfolio per day.

    Suitable for single-league datasets (small k per day). For multi-league
    portfolios where 3^k explodes, use kelly.sizing.build_day_scenarios.
    """
    value = (m["p"] * m["odds"] > 1.0 + min_ev).any(axis=1)
    idx = np.flatnonzero(value)
    days = []
    for _, group in itertools.groupby(idx, key=lambda i: m["date"][i]):
        g = np.array(list(group))
        k = len(g)
        states = np.array(list(itertools.product(range(3), repeat=k)))
        p = np.prod(m["p"][g][np.arange(k), states], axis=1)
        R = np.zeros((len(states), 3 * k + 1))
        for j in range(k):
            R[np.arange(len(states)), 3 * j + states[:, j]] = m["odds"][g[j], states[:, j]]
        R[:, -1] = 1.0
        realised = int(np.flatnonzero((states == m["result"][g]).all(axis=1))[0])
        days.append({"p": p, "R": R, "realised": realised})
    return days
