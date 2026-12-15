# Kelly bet sizing on real football odds

How much should you bet when you think you have an edge? This project sizes bets with the Kelly criterion and its robust variants from Stephen Boyd's group, and tests them on six seasons of real Premier League odds.

![Out-of-sample bankroll paths](outputs/bankroll_out_of_sample.png)

## Key findings

1. **No reliable edge out of sample.** Bets that beat the closing price in 2019 to 2022 stopped doing so in 2022 to 2025.
2. **Sizing still matters.** Risk-constrained Kelly cut the worst drawdown from 13% to 4%, at the cost of some growth.
3. **Max Sharpe goes bankrupt.** Every Kelly variant survived the same bets, as in Uhrín et al. (2021).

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

## What did not work

An earlier version bet at the best price across all bookmakers. Those prices often add up to an arbitrage (in 27 to 47% of matches), so the optimiser bet every outcome and reported a profit that no one could collect at size. Betting at one real bookmaker removed it.

**Limits:** three test seasons is a small sample, Bet365 restricts winning accounts, and the backtest settles same-day matches one after another (the benchmark sizes them jointly).

## Run

```bash
uv sync
uv run python -m kelly.backtest    # edge analysis and sizing, about a minute
uv run python -m kelly.benchmark   # six-strategy benchmark, a few minutes
```

| Path | Contents |
|---|---|
| `kelly/data.py` | Loading odds, margin-free probabilities, payoff matrices, matchday portfolios |
| `kelly/sizing.py` | Kelly, risk-constrained, robust, max Sharpe, and fractional sizing |
| `kelly/evaluate.py` | Closing line value, bootstrap intervals, bankroll simulation, resampling |
| `kelly/plots.py` | The figures |
| `kelly/backtest.py`, `kelly/benchmark.py` | The two experiments |
| `notebooks/` | The first Bernoulli simulation and notes |
| `data/raw/` | Odds data © football-data.co.uk |

## References

- E. Busseti, E. K. Ryu, S. Boyd. [Risk-Constrained Kelly Gambling](https://web.stanford.edu/~boyd/papers/kelly.html). *Journal of Investing*, 2016. [Code](https://github.com/cvxgrp/kelly_code).
- Q. Sun, S. Boyd. [Distributional Robust Kelly Gambling](https://arxiv.org/abs/1812.10371). arXiv, 2018.
- M. Uhrín, G. Šourek, O. Hubáček, F. Železný. [Optimal sports betting strategies in practice: an experimental review](https://arxiv.org/abs/2107.08827). *IMA Journal of Management Mathematics*, 2021.
