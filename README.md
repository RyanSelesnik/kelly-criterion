# Kelly criterion bet sizing

Exploring the Kelly criterion from an optimal control perspective, in Python.

- Finds the growth-optimal bet fraction by maximising expected log wealth with convex optimisation (CVXPY).
- Simulates 1,000 Monte Carlo wealth paths to compare mean and median wealth growth.
- Models an uncertain win probability with a Beta prior and shows its effect on wealth paths.

`main.py` uses simulated bets (win/loss drawn from a Bernoulli distribution). `backtest.py` tests the same sizing on real Premier League odds.

## Backtest on real football odds

`backtest.py` uses six Premier League seasons of pre-match odds from [football-data.co.uk](https://www.football-data.co.uk/englandm.php) (2019/20 to 2024/25).

- **Fair probabilities:** Pinnacle's pre-match odds with the bookmaker margin removed.
- **Bet:** for each match, the outcome with the highest expected value at the best available price (`MaxH`, `MaxD`, `MaxA`, the same snapshot as the Pinnacle odds), if it clears an edge threshold.
- **Stake:** a fraction of the Kelly bet, capped at 5% of the bankroll.
- **No look-ahead:** closing odds are never used. The threshold is chosen on 2019/20 to 2021/22, then tested on 2022/23 to 2024/25.

![Return by edge threshold, in and out of sample](outputs/roi_by_threshold.png)

In sample, every threshold made money, and higher thresholds looked better. Out of sample, every threshold lost money, and higher thresholds lost more. The apparent edge was noise: when the best price disagrees sharply with Pinnacle, Pinnacle is usually right.

![Out-of-sample bankroll paths for full, half, and quarter Kelly](outputs/bankroll_out_of_sample.png)

| Out of sample, 2% threshold (492 bets) | Final bankroll | Return on stake | Max drawdown |
|---|---|---|---|
| Full Kelly | 0.56 | −9.0% | 60.4% |
| Half Kelly | 0.76 | −9.4% | 37.5% |
| Quarter Kelly | 0.86 | −10.6% | 22.4% |

Fractional Kelly does not create an edge, but it limits the damage when the estimated edge is wrong: quarter Kelly cut the worst drawdown from 60% to 22%.

**Limits:** the best available price may not be bettable at size, matches on the same day are bet one after another, and only one outcome per match is considered.

## Run

```bash
uv sync
uv run python main.py       # simulated bets
uv run python backtest.py   # real Premier League odds
```

Figures are in `outputs/`. Odds data © football-data.co.uk, in `data/raw/`.

## Notes

See `kelly.md` for the problem setup:

maximise E[log(rᵀb)] subject to 1ᵀb = 1, b ≥ 0
