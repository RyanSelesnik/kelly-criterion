# Kelly bet sizing: from a coin flip to real football odds

Given a betting edge, **how much of your bankroll should you stake?** This repo tests Kelly sizing—solved as a convex problem in [CVXPY](https://www.cvxpy.org/)—first on a coin flip with a known edge, then on **52,946 real football matches** across 22 European leagues (2018–25). Nothing is fitted or tuned; it studies how sizing behaves when edges are small and noisy.

![Replays at closing odds](outputs/real_replays.png)

**Summary:**
- **Overbetting a noisy edge destroys wealth.** Pre-match bets look `+2.10%` above Pinnacle's fair price, but only **`+0.34%`** survives to kick-off (closing line value, CLV).
- **Realised profits (`+3.77%` ROI) were mostly luck.** Redrawing match outcomes 2,000 times from Pinnacle's closing odds leaves **Full Kelly losing 57% of the time (`0.74×`)**, while **Quarter/Half Kelly grow (`1.21×`–`1.23×`)**.
- **Boyd's risk-constrained Kelly works out of the box**—matching Quarter Kelly without tuning a fraction, while halving worst-case drawdown.

## Formulation

For a single bet at decimal odds $o$ with win probability $p$, Kelly stakes $f^* = (p\,o - 1)/(o - 1)$. Across simultaneous bets with joint outcome probabilities $\pi_i$ and payoff rows $r_i$, choosing bankroll split $b$ (last entry cash) is concave ([`sizing.py`](kelly/sizing.py)):

```math
\underset{b}{\text{maximise}} \quad \sum_i \pi_i \log\left(r_i^\top b\right)
\qquad \text{subject to} \quad \mathbf{1}^\top b = 1, \quad b \succeq 0.
```

Risk-constrained Kelly ([Busseti, Ryu and Boyd, 2016](https://web.stanford.edu/~boyd/papers/kelly.html)) adds one convex constraint bounding $\Pr(\inf_t W_t < \alpha) \le \beta$ (initial-capital floor; here $\alpha = 0.7$, $\beta = 0.1$, $\lambda = \log\beta / \log\alpha$):

```math
\log \sum_i \exp\left(\log \pi_i - \lambda \log\left(r_i^\top b\right)\right) \le 0.
```

## 1. Coin flip (known 10% edge)

A 55% bet at odds 2.0 has $f^* = 10\%$ ([`simulate.py`](kelly/simulate.py), 5,000 runs of 1,000 bets):

| Stake | Growth / bet | Median final | Ever halves bankroll |
|---|---:|---:|---:|
| ½ Kelly (5%) | +0.38% | 43× | 13% |
| Kelly (10%) | +0.50% | 150× | 48% |
| 2× Kelly (20%) | −0.01% | 0.9× | 90% |

With noisy probability estimates (`3 pp` / `5 pp` error), optimal sizing drops to **`0.75×` / `0.55×` Kelly**. With 12 simultaneous bets, joint sizing trims each bet from `10.0%` to `8.27%`.

![Estimation error](outputs/sim_estimation_error.png)

## 2. Real football odds (52,946 matches, zero tuning)

We remove Pinnacle's pre-match margin via the Power method ([Clarke, Kovalchik and Ingram, 2017](https://doi.org/10.11648/j.ajss.20170506.12)) and bet Bet365 whenever $p\,o > 1$ (**7,526 bets**, 14% of matches, avg odds `3.7`). Same-day bets are sized jointly (exact $3^k$ states for $k \le 7$, 4,000 stratified samples on busier days; CVXPY for $\le 500$ states and verified analytic-gradient SLSQP above that). Different matches on the same day are nearly independent (`+0.003` return correlation).

- **Edge (flat stakes):** `+2.10%` pre-match EV · **`+0.34%` CLV** `[+0.12%, +0.57%]` · **`+3.77%` ROI** `[−0.11%, +7.61%]` ([`real_edge.csv`](outputs/real_edge.csv)).

| Sizing rule (7 seasons, 1,316 days) | Actual final | Max DD | Closing replays: median [5th, 95th] | Losing | Ever < 0.7 | 95th DD |
|---|---:|---:|---:|---:|---:|---:|
| Flat 1% per bet | 5.67× | 83% | 0.50× [0.05, 5.61] | 70% | 87% | 97% |
| Single-bet formula, full Kelly | 5.27× | 59% | 0.77× [0.05, 12.13] | 57% | 84% | 98% |
| Joint Kelly, full | 4.94× | 59% | 0.74× [0.05, 11.98] | 57% | 84% | 98% |
| Joint Kelly, ½ | 3.09× | 34% | 1.23× [0.31, 4.94] | 41% | 56% | 81% |
| Joint Kelly, ¼ | 1.91× | 18% | 1.21× [0.61, 2.44] | 33% | 22% | 54% |
| Risk-constrained Kelly | 2.02× | 19% | 1.22× [0.59, 2.57] | 33% | 25% | 56% |

Under *exact* pre-match probabilities, Boyd's bound holds (`7.7% ≤ 10%` ever below `0.7×`, vs `62%` for Full Kelly). Under *closing* odds, estimation error pushes that to `25%`, yet still cuts worst-case 95th-pct drawdown from `98%` to `56%`.

![Worst-case drawdowns](outputs/real_drawdowns.png)

*More figures in `outputs/`: [`sim_growth_curve`](outputs/sim_growth_curve.png) · [`sim_wealth_paths`](outputs/sim_wealth_paths.png) · [`sim_simultaneous`](outputs/sim_simultaneous.png) · [`real_edge_by_season`](outputs/real_edge_by_season.png) · [`real_same_day`](outputs/real_same_day.png) · [`real_bankroll`](outputs/real_bankroll.png).*

## Limitations

- **Not a live strategy:** `+0.34%` CLV is tiny, realised gains were lucky, and retail books limit winning accounts ([Kaunitz, Zhong and Kreiner, 2017](https://arxiv.org/abs/1710.02824)).
- **Asynchronous snapshots:** [football-data.co.uk](https://www.football-data.co.uk/) pre-match odds are not guaranteed simultaneous, so part of any gap reflects timing lag rather than live executable quotes.
- **Estimated probabilities:** Pinnacle's closing line is sharp, not exact truth—reinforcing fractional sizing.

## Run

```bash
uv sync
uv run python -m kelly.simulate   # coin simulation (~5 s)
uv run python -m kelly.backtest   # 52,946 matches, 22 leagues (~15 s)
uv run pytest                     # unit tests (CVXPY vs closed form & SLSQP)
```

References: Kelly (1956) · Busseti, Ryu & Boyd (2016) · Baker & McHale (2013) · Clarke, Kovalchik & Ingram (2017) · Whitrow (2007) · Kaunitz, Zhong & Kreiner (2017).
