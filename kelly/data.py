"""Load Premier League odds from football-data.co.uk and turn them into bets.

Probabilities come from Pinnacle's pre-match odds with the margin removed.
Bets are placed at Bet365's pre-match odds. Pinnacle's closing odds are kept
only to score bets (closing line value), never to choose them.
"""

import itertools
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "outputs"

TRAIN = ["1920", "2021", "2122"]  # in sample, used for tuning
TEST = ["2223", "2324", "2425"]   # out of sample, never tuned on
OUTCOMES = ["H", "D", "A"]


def load(seasons: list[str]) -> pd.DataFrame:
    """Matches from the given seasons with complete odds, in kick-off order."""
    frames = [pd.read_csv(RAW / f"E0_{s}.csv", encoding="latin-1").assign(Season=s)
              for s in seasons]
    df = pd.concat(frames, ignore_index=True)
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)
    cols = [f"{b}{o}" for b in ("PS", "PSC", "B365") for o in OUTCOMES] + ["FTR"]
    return df.dropna(subset=cols).sort_values(["Date", "Time"]).reset_index(drop=True)


def fair_probs(df: pd.DataFrame, prefix: str) -> np.ndarray:
    """Margin-free probabilities from one bookmaker's odds (proportional method)."""
    inv = np.column_stack([1 / df[f"{prefix}{o}"] for o in OUTCOMES])
    return inv / inv.sum(axis=1, keepdims=True)


def matches(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """One row per match: probabilities, Bet365 odds, and the result."""
    return {
        "p": fair_probs(df, "PS"),
        "p_close": fair_probs(df, "PSC"),
        "odds": np.column_stack([df[f"B365{o}"] for o in OUTCOMES]),
        "result": df["FTR"].map({"H": 0, "D": 1, "A": 2}).to_numpy(),
        "date": df["Date"].to_numpy(),
    }


def payoffs(odds: np.ndarray) -> np.ndarray:
    """Payoff matrix R for one match: R[i] @ b is the wealth multiplier if
    outcome i happens, with b = (home, draw, away, cash)."""
    return np.column_stack([np.diag(odds), np.ones(len(odds))])


def matchdays(m: dict[str, np.ndarray]) -> list[dict]:
    """Group matches with a value bet by date into one portfolio per day.

    Joint outcomes of the k matches are enumerated (3^k states), with
    probabilities from treating the matches as independent.
    """
    value = (m["p"] * m["odds"] > 1).any(axis=1)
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
