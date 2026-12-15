# Kelly criterion bet sizing

Exploring the Kelly criterion from an optimal control perspective, in Python.

- Finds the growth-optimal bet fraction by maximising expected log wealth with convex optimisation (CVXPY).
- Simulates 1,000 Monte Carlo wealth paths to compare mean and median wealth growth.
- Models an uncertain win probability with a Beta prior and shows its effect on wealth paths.

`main.py` uses simulated bets (win/loss drawn from a Bernoulli distribution). `backtest.py` tests the same sizing on real Premier League odds.

## Backtest on real football odds

`backtest.py` tests Kelly sizing on six Premier League seasons of pre-match odds from [football-data.co.uk](https://www.football-data.co.uk/englandm.php).

- **Probabilities:** Pinnacle's pre-match odds with the bookmaker margin removed. Pinnacle is the sharpest public price.
- **Bets:** any outcome where Bet365's pre-match price (same snapshot) has positive expected value. A single bookmaker, so every price could really be taken.
- **Sizing:** home, draw, and away are sized jointly with cash, using three methods from `kelly_boyd.py`:
  - fractional Kelly,
  - risk-constrained Kelly ([Busseti, Ryu, Boyd 2016](https://web.stanford.edu/~boyd/papers/kelly.html)), the same constraint as their [code](https://github.com/cvxgrp/kelly_code),
  - distributionally robust Kelly ([Sun and Boyd](https://arxiv.org/abs/1812.10371)) with a box uncertainty set (their Theorem 2).
- **Honest evaluation:** 2019/20 to 2021/22 is in sample, 2022/23 to 2024/25 is out of sample, and nothing is tuned on the out-of-sample seasons. Pinnacle's closing odds only score the bets (closing line value). They never choose them.

### Is there an edge?

![Closing line value and return, in and out of sample](outputs/edge_in_vs_out_of_sample.png)

| Flat stakes | Bets | Closing line value | Beat the close | Return (95% bootstrap interval) |
|---|---|---|---|---|
| In sample, 2019 to 2022 | 133 | +3.3% | 59% | +13.4% (−30% to +61%) |
| Out of sample, 2022 to 2025 | 120 | −0.6% | 44% | +2.9% (−37% to +47%) |

In sample, the bets beat Pinnacle's closing price, the usual sign of a real edge. Out of sample they did not, and the small positive return sits inside a very wide interval. About 120 bets on long odds (average 7.5) cannot separate a small edge from luck.

### How much to bet

![Growth against drawdown for fractional and risk-constrained Kelly](outputs/growth_vs_drawdown.png)

Risk-constrained Kelly controls drawdown exactly as designed, but on this data it traces the same growth-drawdown curve as simple fractional Kelly. Distributionally robust Kelly with a ±2 percentage point box placed no bets at all: Bet365's mispricings are smaller than that uncertainty, which is itself a useful warning about the edge.

![Out-of-sample bankroll paths](outputs/bankroll_out_of_sample.png)

| Out of sample (119 bets) | Final bankroll | Worst drawdown |
|---|---|---|
| Full Kelly | 1.071 | 13.3% |
| Half Kelly | 1.039 | 6.9% |
| Risk-constrained Kelly (α = 0.7, β = 0.1) | 1.022 | 3.7% |
| Robust Kelly (±2 pp box) | no bets | — |

### Benchmark of betting strategies

`benchmark.py` repeats the protocol of [Uhrín, Šourek, Hubáček and Železný (2021)](https://arxiv.org/abs/2107.08827), an experimental review of betting strategies:

- each matchday is one portfolio, sizing every match played that day jointly over all 3^k joint outcomes,
- six strategies from their Table 1: Kelly, fractional Kelly, max Sharpe, fractional max Sharpe, drawdown-constrained Kelly (Boyd), and distributionally robust Kelly,
- each strategy's setting is tuned on 2019/20 to 2021/22, maximising median wealth while keeping the 5th percentile above 0.9, as in the paper,
- 1,000 out-of-sample runs on 2022/23 to 2024/25, each dropping a random 10% of matchdays and shuffling the order.

![Benchmark of six betting strategies](outputs/benchmark_strategies.png)

| Out of sample (100 matchdays) | Setting | Median bankroll | 5th to 95th percentile | Ruin |
|---|---|---|---|---|
| Kelly | — | 1.079 | 0.961 to 1.128 | 0% |
| Robust Kelly | η = 0.01 | 1.069 | 0.966 to 1.098 | 0% |
| Fractional Kelly | 0.5× | 1.043 | 0.982 to 1.066 | 0% |
| Drawdown Kelly (Boyd) | α = 0.5 | 1.039 | 0.984 to 1.060 | 0% |
| Fractional max Sharpe | 0.02× | 0.992 | 0.781 to 1.207 | 0% |
| Max Sharpe | — | 0 | 0 | 100% |

The ranking matches the paper. Max Sharpe puts the whole bankroll on each portfolio and goes bankrupt, while every Kelly variant survives. Fractional and drawdown-constrained Kelly give the narrowest spread. The resampling only reshuffles the same 100 matchdays, so it shows how sizing shapes the outcome, not whether the edge is real: the closing line value above says it probably is not.

### What did not work

An earlier version bet at the best price across all bookmakers. Those best prices often add up to an arbitrage (in 27 to 47% of matches), so the optimiser bet every outcome and reported a risk-free profit that no one could actually collect at size. Restricting bets to one real bookmaker removed it.

**Limits:** matches on the same day are bet one after another, Bet365 limits winning accounts, and three seasons of out-of-sample data is short.

## Run

```bash
uv sync
uv run python main.py       # simulated bets
uv run python backtest.py   # real Premier League odds, about a minute
uv run python benchmark.py  # strategy benchmark, a few minutes
```

Figures are in `outputs/`. Odds data © football-data.co.uk, in `data/raw/`.

## Notes

See `kelly.md` for the problem setup:

maximise E[log(rᵀb)] subject to 1ᵀb = 1, b ≥ 0
