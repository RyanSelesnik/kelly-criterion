"""Load football-data.co.uk 1X2 odds and turn bookmaker prices into probabilities.

Fair probabilities come from Pinnacle's pre-match odds with the margin removed
by the Power method (Clarke, Kovalchik and Ingram, 2017). Bets are placed at
Bet365's pre-match odds. Pinnacle's closing odds are used only to score bets
(closing line value), never to choose them.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "outputs"

SEASONS: tuple[str, ...] = ("1819", "1920", "2021", "2122", "2223", "2324", "2425")
OUTCOMES: tuple[str, ...] = ("H", "D", "A")

# football-data.co.uk league codes: England, Scotland, Germany, Italy, Spain,
# France, Netherlands, Belgium, Portugal, Turkey, Greece
LEAGUES: tuple[str, ...] = (
    "E0", "E1", "E2", "E3", "EC", "SC0", "SC1", "SC2", "SC3", "D1", "D2",
    "I1", "I2", "SP1", "SP2", "F1", "F2", "N1", "B1", "P1", "T1", "G1",
)
ODDS_COLS: tuple[str, ...] = tuple(f"{book}{o}" for book in ("PS", "PSC", "B365") for o in OUTCOMES)


@dataclass(frozen=True, slots=True)
class Matches:
    """Aligned arrays for one match per row: fair probs, Bet365 odds, close probs, results."""

    p: np.ndarray
    p_close: np.ndarray
    odds: np.ndarray
    result: np.ndarray
    date: np.ndarray
    season: np.ndarray


def load(seasons: Sequence[str] = SEASONS, leagues: Sequence[str] = LEAGUES) -> pd.DataFrame:
    """Matches with a result and valid Pinnacle and Bet365 1X2 odds, in kick-off order."""
    frames = []
    for league in leagues:
        for season in seasons:
            path = RAW / f"{league}_{season}.csv"
            if path.exists() and path.stat().st_size:
                part = pd.read_csv(path, encoding="latin-1", on_bad_lines="skip", low_memory=False)
                meta = pd.DataFrame({"Season": season, "League": league}, index=part.index)
                frames.append(pd.concat([part, meta], axis=1))
    df = pd.concat(frames, ignore_index=True)
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, format="mixed")
    for col in ODDS_COLS:
        df[col] = pd.to_numeric(df.get(col), errors="coerce")
    df = df.dropna(subset=[*ODDS_COLS, "FTR"])
    valid = (df[list(ODDS_COLS)] > 1.0).all(axis=1) & df["FTR"].isin(OUTCOMES)
    df = df.loc[valid].copy()
    df["Time"] = df["Time"].fillna("00:00")
    return df.sort_values(["Date", "Time", "League"], kind="stable").reset_index(drop=True)


def devig_power(odds: np.ndarray, n_iter: int = 20) -> np.ndarray:
    """Remove bookmaker margin with the Power method: solve sum_i (1/o_i)^k = 1.

    Raising each implied probability to a common exponent k > 1 shrinks longshots
    more than favourites, matching how bookmakers distribute their overround.
    """
    inv = 1.0 / np.clip(odds, 1.001, None)
    log_inv = np.log(inv)
    k = np.ones((len(odds), 1))
    for _ in range(n_iter):
        pk = inv ** k
        deriv = (pk * log_inv).sum(axis=1, keepdims=True)
        k -= (pk.sum(axis=1, keepdims=True) - 1.0) / np.where(np.abs(deriv) < 1e-12, -1e-12, deriv)
    p = inv ** k
    return p / p.sum(axis=1, keepdims=True)


def matches(df: pd.DataFrame) -> Matches:
    """Build typed Match arrays: Pinnacle fair probs, Bet365 odds, closing probs, results."""
    def book_odds(prefix: str) -> np.ndarray:
        return df[[f"{prefix}{o}" for o in OUTCOMES]].to_numpy(dtype=float)

    return Matches(
        p=devig_power(book_odds("PS")),
        p_close=devig_power(book_odds("PSC")),
        odds=book_odds("B365"),
        result=df["FTR"].map({"H": 0, "D": 1, "A": 2}).to_numpy(),
        date=df["Date"].to_numpy(),
        season=df["Season"].to_numpy(),
    )
