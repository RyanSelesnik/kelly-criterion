# Kelly bet sizing on real football odds

How much should you bet when you think you have an edge? This project sizes bets with the Kelly criterion and its robust variants from Stephen Boyd's group, and tests them on six seasons of real Premier League odds.

![Out-of-sample bankroll paths](outputs/bankroll_out_of_sample.png)

## Key findings

1. **Premier League: no reliable edge.** Bets that beat the closing price in 2019 to 2022 stopped doing so in 2022 to 2025.
2. **Across 22 leagues, a small edge survives out of sample.** Bets where Bet365 offers 5% more than Pinnacle's fair price beat Pinnacle's closing price by 2.1% on average (95% interval 0.7% to 3.5%), over 592 out-of-sample bets. It comes from lower divisions, where Bet365 is slower to move. Returns are still too noisy to prove a profit.
3. **Our own goals model adds nothing.** It is as well calibrated as the market but less sharp, and neither pooling nor the decorrelation loss of Hubáček et al. turns it into an edge.
4. **Sizing matters.** Risk-constrained Kelly cut the worst drawdown from 13% to 4% in the Premier League, and max Sharpe went bankrupt in every run.

## The problem

A matchday has outcomes $i = 1, \dots, n$ with probabilities $\pi_i$. A bet vector $b$ splits the bankroll across the outcomes and cash. If outcome $i$ happens, wealth multiplies by $r_i^\top b$, where $r_i$ pays the decimal odds on bets that win, $0$ on bets that lose, and $1$ on cash.

**Kelly** maximises the expected log growth of wealth:

```math
\begin{aligned}
\underset{b}{\text{maximise}} \quad & \sum_{i=1}^{n} \pi_i \log\left(r_i^\top b\right) \\
\text{subject to} \quad & \mathbf{1}^\top b = 1, \quad b \succeq 0.
\end{aligned}
```

**Fractional Kelly** bets a fraction $f$ of the Kelly bet and keeps the rest in cash.

**Risk-constrained Kelly** ([Busseti, Ryu, Boyd, 2016](https://web.stanford.edu/~boyd/papers/kelly.html)) adds a convex constraint that guarantees $\Pr(\text{wealth ever falls below } \alpha) \le \beta$:

```math
\log \sum_{i=1}^{n} \exp\left(\log \pi_i - \lambda \log\left(r_i^\top b\right)\right) \le 0,
\qquad \lambda = \frac{\log \beta}{\log \alpha}.
```

**Distributionally robust Kelly** ([Sun and Boyd](https://arxiv.org/abs/1812.10371)) admits that $\pi$ is only an estimate $\hat\pi$, and maximises growth under the worst probabilities in a box around it:

```math
\underset{b}{\text{maximise}} \quad \min_{\pi \in \Pi} \sum_{i=1}^{n} \pi_i \log\left(r_i^\top b\right),
\qquad \Pi = \left\{ \pi \ge 0,\ \mathbf{1}^\top \pi = 1,\ |\pi - \hat\pi| \le \rho \right\}.
```

**Max Sharpe** maximises the expected return per unit of standard deviation, $\mu^\top b \,/\, \sqrt{b^\top \Sigma b}$.

All of them are solved with CVXPY in [`kelly/sizing.py`](kelly/sizing.py).

## Data and method

- **Odds:** six Premier League seasons from [football-data.co.uk](https://www.football-data.co.uk/englandm.php), 2019/20 to 2024/25.
- **Probabilities:** Pinnacle's pre-match odds with the bookmaker margin removed, $\hat\pi_i = (1/o_i) / \sum_j (1/o_j)$. Pinnacle is the sharpest public price.
- **Bets:** any outcome where Bet365's pre-match price has positive expected value, $\hat\pi_i\, o_i^{\text{B365}} > 1$. One real bookmaker, so every price could actually be taken.
- **Train and test:** 2019/20 to 2021/22 is in sample, 2022/23 to 2024/25 is out of sample. Nothing is tuned on the test seasons.
- **Closing line value:** the expected return of a bet at Pinnacle's closing probabilities. Betting firms use it to judge skill because it is far less noisy than profit. Closing odds only score bets, they never choose them.

## Results

### Is there an edge?

![Closing line value and return, in and out of sample](outputs/edge_in_vs_out_of_sample.png)

In sample, 59% of bets beat the closing price, averaging +3.3%. Out of sample only 44% did (−0.6%). The returns on the right swing so widely that about 120 bets at average odds of 7.5 cannot tell a small edge from luck.

### How much to bet

![Growth against drawdown for fractional and risk-constrained Kelly](outputs/growth_vs_drawdown.png)

Risk-constrained Kelly holds drawdown down exactly as designed, but on this data it traces the same trade-off as plain fractional Kelly. Robust Kelly with a ±2 percentage point box placed no bets at all, because Bet365's mispricings are smaller than that uncertainty.

### Benchmark of six strategies

[`kelly/benchmark.py`](kelly/benchmark.py) follows the protocol of [Uhrín, Šourek, Hubáček and Železný (2021)](https://arxiv.org/abs/2107.08827). Each matchday is one portfolio over every combination of its results. Each strategy's setting is tuned in sample, then run 1,000 times out of sample with a random 10% of matchdays dropped.

![Benchmark of six betting strategies](outputs/benchmark_strategies.png)

| Strategy | Setting | Median bankroll | Ruined |
|---|---|---|---|
| Kelly | | 1.079 | 0% |
| Robust Kelly | $\rho = 0.01\,\hat\pi$ | 1.069 | 0% |
| Fractional Kelly | $f = 0.5$ | 1.043 | 0% |
| Risk-constrained Kelly | $\alpha = 0.5,\ \beta = 0.1$ | 1.039 | 0% |
| Fractional max Sharpe | $f = 0.02$ | 0.992 | 0% |
| Max Sharpe | | 0 | 100% |

The resampling reuses the same 100 matchdays. It shows how sizing shapes the outcome, not whether the edge is real.

## Scaling up: 22 leagues

[`kelly/leagues.py`](kelly/leagues.py) applies the same rule to 22 European leagues (England, Scotland, Germany, Italy, Spain, France, the Netherlands, Belgium, Portugal, Turkey, and Greece), about 53,000 matches. The expected-value threshold is chosen in sample, as the one with the best closing line value among thresholds with at least 300 bets.

![Closing line value and return across 22 leagues](outputs/edge_all_leagues.png)

| Bets with expected value above | In sample: bets, closing line value | Out of sample: bets, closing line value (95% interval) |
|---|---|---|
| 0% | 4,346, +1.0% | 3,429, +0.5% (+0.1% to +0.9%) |
| 2% | 2,061, +2.6% | 1,566, +1.2% (+0.5% to +1.9%) |
| 5% (chosen) | 724, +4.9% | 592, +2.1% (+0.7% to +3.5%) |
| 10% | 174, +8.4% | 170, +3.7% (+0.4% to +6.9%) |

The edge shrinks out of sample but stays above zero, and it grows with the threshold, as a real edge should. The Premier League is one of the few leagues where it is negative. Flat-stake returns (+5.7%, interval −15% to +29%) are still too noisy to confirm it, and sized with quarter Kelly the bankroll ends flat (1.007) after an 18% drawdown.

![Out-of-sample bankroll across 22 leagues](outputs/bankroll_all_leagues.png)

### Our own probabilities

[`kelly/model.py`](kelly/model.py) fits a goals model per league, walking forward week by week: home and away goals are Poisson, with attack and defence strengths per team, as in the core of Dixon and Coles (1997), with older matches down-weighted (one-year half-life).

![Calibration of the market and the goals model](outputs/calibration.png)

The model is well calibrated, but its out-of-sample log loss (1.014) is worse than the market's (0.996). Pooling the two puts a slightly negative weight on the model, and the pooled probabilities lose to the closing price. Following [Hubáček, Šourek and Železný (2020)](https://arxiv.org/abs/2010.12508), the model was also recalibrated with their decorrelation loss, which penalises agreeing with the market:

```math
\frac{1}{N} \sum_{j=1}^{N} \sum_{k} \left(t_{jk} - r_{jk}\right)^2 - \gamma \left(t_{jk} - m_{jk}\right)^2 .
```

Raising $\gamma$ from 0 to 0.8 lowered the correlation with the market and improved closing line value slightly (−6.4% to −5.8%), but every setting still lost to the close. Their model used detailed player statistics; goals alone do not carry information the market lacks.

## What did not work

An earlier version bet at the best price across all bookmakers. Those prices often add up to an arbitrage (in 27 to 47% of matches), so the optimiser bet every outcome and reported a profit that no one could collect at size. Betting at one real bookmaker removed it.

**Limits:** Bet365 prices are a single snapshot (football-data.co.uk collects them a day or two before kick-off), three test seasons is a small sample, Bet365 restricts winning accounts, and the backtest settles same-day matches one after another (the benchmark sizes them jointly).

## Run

```bash
uv sync
uv run python -m kelly.backtest    # edge analysis and sizing, about a minute
uv run python -m kelly.benchmark   # six-strategy benchmark, a few minutes
uv run python -m kelly.leagues     # 22 leagues and the goals model, about a minute
```

| Path | Contents |
|---|---|
| `kelly/data.py` | Loading odds, margin-free probabilities, payoff matrices, matchday portfolios |
| `kelly/sizing.py` | Kelly, risk-constrained, robust, max Sharpe, and fractional sizing |
| `kelly/evaluate.py` | Closing line value, bootstrap intervals, bankroll simulation, resampling |
| `kelly/plots.py` | The figures |
| `kelly/model.py` | Walk-forward Poisson goals model, pooling, and the decorrelation loss |
| `kelly/backtest.py`, `kelly/benchmark.py`, `kelly/leagues.py` | The three experiments |
| `notebooks/` | The first Bernoulli simulation and notes |
| `data/raw/` | Odds data © football-data.co.uk |

## References

- E. Busseti, E. K. Ryu, S. Boyd. [Risk-Constrained Kelly Gambling](https://web.stanford.edu/~boyd/papers/kelly.html). *Journal of Investing*, 2016. [Code](https://github.com/cvxgrp/kelly_code).
- Q. Sun, S. Boyd. [Distributional Robust Kelly Gambling](https://arxiv.org/abs/1812.10371). arXiv, 2018.
- M. Dixon, S. Coles. Modelling association football scores and inefficiencies in the football betting market. *Journal of the Royal Statistical Society C*, 1997.
- O. Hubáček, G. Šourek, F. Železný. [Beating the market with a bad predictive model](https://arxiv.org/abs/2010.12508). arXiv, 2020.
- C. Walsh, A. Joshi. [Machine learning for sports betting: should model selection be based on accuracy or calibration?](https://arxiv.org/abs/2303.06021) *Machine Learning with Applications*, 2024.
- M. Uhrín, G. Šourek, O. Hubáček, F. Železný. [Optimal sports betting strategies in practice: an experimental review](https://arxiv.org/abs/2107.08827). *IMA Journal of Management Mathematics*, 2021.
