# Kelly bet sizing on real football odds

How much should you bet when you think you have an edge? This project extracts fair match probabilities across 22 European football leagues (52,946 matches, 2018/19 to 2024/25) and sizes simultaneous matchday portfolios using the Kelly criterion and its risk-constrained and distributionally robust variants, solved as convex optimisation problems in CVXPY.

![Multi-market flat ROI and equal-leverage simultaneous bankroll paths](outputs/multimarket_portfolio.png)

Four findings hold strictly out of sample (2022/23 to 2024/25, 23,223 matches, all weights and thresholds fitted on 2019/20 to 2021/22):

- Naive proportional margin removal ignores favourite-longshot bias and created a phantom +2.1% closing line value (CLV) on longshots; scored against calibrated Power-devigged closing odds, those exact 592 bets had −5.0% CLV.
- A 10-parameter cross-market consensus beats Pinnacle pre-match on out-of-sample log-loss (0.99657 vs 0.99662) and finds a statistically significant Bet365 closing edge (+1.31% CLV across 1,198 bets at positive expected value; +3.19% on 103 bets above 3%).
- Public match statistics (Dixon-Coles goals, shots on target, corners, and pi-ratings) improve substantially over a baseline Poisson model (log-loss 1.0143 → 1.0083) yet still trail pre-match odds (0.9955).
- Expanding from match results alone to a correlated three-market portfolio (match result, Asian Handicap, and Over/Under 2.5) with Empirical-Bayes edge shrinkage and risk constraints improves growth at equal leverage (+6.7% at 8.0% worst drawdown; +3.7% flat return across all three test seasons), though the 95% clustered return interval (−2.7% to +10.4%) still spans zero.

## Data and evaluation

All odds and match statistics come from [football-data.co.uk](https://www.football-data.co.uk/englandm.php) across 22 European divisions, leaving 52,946 valid matches after dropping 7 rows with corrupted odds ($\le 1.0$). Season 2018/19 warms up team ratings; 2019/20 to 2021/22 is strictly in sample; 2022/23 to 2024/25 is strictly out of sample. Every bet is placed at a single real bookmaker (Bet365 pre-match odds), removing synthetic cross-bookmaker arbitrage. Test-set Pinnacle closing odds only score bets (CLV) and never choose them. Confidence intervals use matchday-clustered bootstrapping to account for same-day correlation.

## Extracting fair probabilities

Bookmakers load more margin onto longshots than onto favourites. Dividing raw implied probabilities $1/o_i$ proportionally overstates longshots by roughly two percentage points and understates heavy favourites by a similar amount. The Power method ([Clarke, Kovalchik and Ingram, 2017](https://doi.org/10.11648/j.ajss.20170506.12)) corrects this by solving for a single exponent $k \ge 1$:

```math
\sum_{i} \left(\frac{1}{o_i}\right)^k = 1, \qquad \hat\pi_i = \left(\frac{1}{o_i}\right)^k.
```

Pinnacle is sharp, yet pre-match prices from the broader market carry additional information: in training data, Pinnacle moves roughly a third of the way toward the market average before kick-off. A bounded 10-parameter log-linear consensus pools Power-devigged pre-match odds from Pinnacle (`0.51`), the market average (`0.38`), Bet365 (`0.06`), and the market maximum (`0.06`), plus pre-match Asian Handicap and Over/Under 2.5 spreads:

```math
\log \tilde p_c = a_c + \sum_{m} w_m \log p_c^{(m)} + \text{cross-market spreads}, \qquad w_m \ge 0.
```

![Favourite-longshot bias audit and out-of-sample log-loss](outputs/flb_devigging_audit.png)

Out of sample across 23,223 matches, the cross-market consensus achieves lower log-loss (`0.99657`), Brier score (`0.59559`), and classwise calibration error (`0.00917`) than Pinnacle pre-match under proportional (`0.99707`), Shin (`0.99667`), or Power (`0.99662`) margin removal.

Evaluating Bet365 match-result bets against Power-devigged Pinnacle closing odds exposes the proportional-devigging artefact. Selecting on proportional probabilities at EV > 5% hunted longshots (average odds 8.57) whose true closing value was −5.04%. Switching to the cross-market consensus flips closing value to +1.31% across 1,198 bets (average odds 3.48, flat ROI +5.4%) and +3.19% on the 103 bets above the in-sample chosen 3% threshold (where finite-sample outcome variance still dominates small samples).

![Out-of-sample CLV and return across 22 leagues](outputs/edge_all_leagues.png)

## Can our own model beat the market?

To test whether match history carries unpriced information, [`kelly/model.py`](kelly/model.py) walks forward week by week without using current-match odds, upgrading from an independent Poisson baseline to Dixon-Coles ($+\rho$), a Shots-on-Target Poisson model, Wheatcroft GAP ratings (goals, shots, shots on target, corners), and Constantinou-Fenton pi-ratings. Across 21,772 out-of-sample matches with full team history, this reduces log-loss from `1.0143` to `1.0083` (+130 nats), cuts calibration error by 32%, and fixes draw underprediction (`24.5%` → `25.8%` vs `26.0%` actual).

Yet the market still sits far ahead (`0.9955`). In a price-controlled regression of closing probabilities ([Yushkov, 2026](https://arxiv.org/abs/2612.08019)), the fundamental model receives a weight of `+0.019` (moving $R^2$ from `0.96675` to `0.96678`). Retraining the fundamental feature weights directly with the decorrelation loss of [Hubáček, Šourek and Železný (2020)](https://arxiv.org/abs/2010.12508) lowers market correlation (`0.944` → `0.934`) while leaving CLV near `−7.9%`. Public match statistics are already reflected in bookmaker odds.

![Fundamental model ablation and Winner's Curse shrinkage](outputs/model_ablation_and_winners_curse.png)

Even with the cross-market consensus, conditioning on positive expected value ($\hat p \cdot o > 1$) selects upward estimation errors ("Winner's Curse"). Regressing realised closing value on plug-in expected value strictly in sample gives an Empirical-Bayes shrinkage rule ([Baker and McHale, 2013](https://doi.org/10.1287/deca.2013.0271)) applied before bet sizing:

```math
\mathbb{E}[\text{CLV} \mid \text{EV} > 0] = a + b\,\text{EV} \qquad (b = 0.53\text{ on match results}).
```

## Sizing simultaneous bets

On a matchday with $k$ simultaneous matches and joint outcome states $i = 1, \dots, n$ with probabilities $\pi_i$, a bet vector $b \succeq 0$ ($\mathbf{1}^\top b = 1$) allocates the bankroll across eligible outcomes and cash. If state $i$ occurs, wealth multiplies by $r_i^\top b$, where $r_i$ pays decimal odds on winning bets, $0$ on losing bets, and $1$ on cash.

Kelly maximises expected log-wealth growth:

```math
\begin{aligned}
\underset{b}{\text{maximise}} \quad & \sum_{i=1}^{n} \pi_i \log\left(r_i^\top b\right) \\
\text{subject to} \quad & \mathbf{1}^\top b = 1, \quad b \succeq 0.
\end{aligned}
```

Fractional Kelly scales risky bets by $f \in (0, 1)$ and keeps the remainder in cash. Risk-constrained Kelly ([Busseti, Ryu and Boyd, 2016](https://web.stanford.edu/~boyd/papers/kelly.html)) adds a convex constraint guaranteeing $\Pr(\text{wealth ever falls below } \alpha) \le \beta$ under the model distribution:

```math
\log \sum_{i=1}^{n} \exp\left(\log \pi_i - \lambda \log\left(r_i^\top b\right)\right) \le 0,
\qquad \lambda = \frac{\log \beta}{\log \alpha}.
```

Distributionally robust Kelly ([Sun and Boyd, 2018](https://arxiv.org/abs/1812.10371)) maximises worst-case expected log growth over an ambiguity set $\Pi$ around $\hat\pi$ — implemented in [`kelly/sizing.py`](kelly/sizing.py) for box ($|\pi - \hat\pi| \le \rho$, LP dual), ellipsoidal ($\|\pi - \hat\pi\|_2 \le \rho$, SOCP dual), and KL-divergence ($D_{\text{KL}}(\pi \| \hat\pi) \le \delta$, exponential-cone dual) sets:

```math
\underset{b}{\text{maximise}} \quad \min_{\pi \in \Pi} \sum_{i=1}^{n} \pi_i \log\left(r_i^\top b\right).
```

Across 22 leagues, up to 129 matches kick off on a single day (71 at the exact same minute), so exact $3^k$ state enumeration explodes. Following [Whitrow (2007)](https://academic.oup.com/jrsssc/article/56/5/607/7112841), we use exact enumeration for $k \le 6$ and antithetic Latin-Hypercube stratified Monte Carlo Sample Average Approximation ($S = 2{,}048$) for larger matchdays. In [`kelly/multimarket.py`](kelly/multimarket.py), match results, Asian Handicap (exact quarter-ball and whole-ball settlement), and Over/Under 2.5 are sized jointly with a rank-matched Gaussian copula and directional de-duplication so no match is double-bet.

| Out-of-sample simultaneous portfolio (2022/23–2024/25) | Bets | Final bankroll | Worst drawdown | Resample 5th–95th |
|---|---:|---:|---:|---|
| Match result only, shrunk 0.25× Kelly | 796 | 0.980 | 3.2% | 0.962–1.001 |
| Three markets, shrunk 0.25× Kelly | 1,404 | 1.062 | 7.5% | 1.006–1.104 |
| Three markets, shrunk risk-constrained ($\alpha = 0.7, \beta = 0.1$) | 1,404 | 1.067 | 8.0% | 1.007–1.113 |
| Three markets, shrunk 0.5× Kelly | 1,405 | 1.119 | 14.7% | 1.005–1.210 |
| Three markets, unshrunk full Kelly | 1,720 | 1.364 | 42.4% | 0.988–1.790 |

To compare sizing rules cleanly under the protocol of [Uhrín, Šourek, Hubáček and Železný (2021)](https://arxiv.org/abs/2107.08827), [`kelly/benchmark.py`](kelly/benchmark.py) tunes seven strategies in sample on exact $3^k$ Premier League matchday portfolios and evaluates 1,000 resampled test runs (shuffling matchdays and dropping 10%). Every Kelly variant survives near `1.00–1.03`; unscaled max Sharpe ($\mu^\top b / \sqrt{b^\top \Sigma b}$ with zero cash) goes bankrupt in every run.

![Benchmark of seven betting strategies](outputs/benchmark_strategies.png)

## Limits and what did not work

Taking the best price across all bookmakers formed synthetic arbitrages in 27–47% of matches and was discarded in favour of single-bookmaker Bet365 execution. Uniform-radius distributionally robust Kelly (box, $\ell_2$, and KL) acted as a high-pass filter that discarded diversified 2–5% EV bets and concentrated exposure in extreme-EV outliers. In practice, Bet365 odds come from a single pre-match snapshot, soft bookmakers restrict winning accounts ([Kaunitz, Zhong and Kreiner, 2017](https://arxiv.org/abs/1710.02824)), and three test seasons remain too short to statistically prove bankroll profitability from a ~1.3% closing edge.

## Run

```bash
uv sync
uv run python -m kelly.backtest     # Premier League edge and simultaneous sizing (~10 s)
uv run python -m kelly.benchmark    # 7-strategy Uhrin et al. benchmark (~15 s)
uv run python -m kelly.leagues      # 22 leagues: devigging, consensus, fundamentals (~20 s cached)
uv run python -m kelly.multimarket  # 3-market correlated simultaneous portfolio (~20 s)
```

| File | Role |
|---|---|
| [`kelly/data.py`](kelly/data.py) | Odds loading and cleaning, Power/Shin/proportional margin removal, exact $3^k$ matchdays |
| [`kelly/sizing.py`](kelly/sizing.py) | Kelly, risk-constrained, box/KL/ellipsoidal robust, max Sharpe, Whitrow SAA |
| [`kelly/evaluate.py`](kelly/evaluate.py) | Clustered bootstrap intervals, scoring rules, Yushkov test, Winner's Curse shrinkage |
| [`kelly/model.py`](kelly/model.py) | Poisson, Dixon-Coles ($+\rho$), SoT, pi-ratings, GAP, feature-level Hubáček, consensus |
| [`kelly/plots.py`](kelly/plots.py) | Tufte-style figures |
| [`kelly/backtest.py`](kelly/backtest.py), [`benchmark.py`](kelly/benchmark.py), [`leagues.py`](kelly/leagues.py), [`multimarket.py`](kelly/multimarket.py) | The four experiments |

## References

- R. D. Baker, I. G. McHale. [Optimal Betting Under Parameter Uncertainty: Improving the Kelly Criterion](https://doi.org/10.1287/deca.2013.0271). *Decision Analysis*, 2013.
- E. Busseti, E. K. Ryu, S. Boyd. [Risk-Constrained Kelly Gambling](https://web.stanford.edu/~boyd/papers/kelly.html). *Journal of Investing*, 2016.
- S. R. Clarke, S. A. Kovalchik, M. Ingram. [Adjusting Bookmaker's Odds to Allow for Overround](https://doi.org/10.11648/j.ajss.20170506.12). *Am. J. Sports Science*, 2017.
- A. C. Constantinou, N. E. Fenton. Determining the level of ability of football teams by dynamic pi-ratings. *JQAS*, 2013.
- M. Dixon, S. Coles. Modelling association football scores and inefficiencies in the football betting market. *JRSS C*, 1997.
- O. Hubáček, G. Šourek, F. Železný. [Beating the market with a bad predictive model](https://arxiv.org/abs/2010.12508). arXiv, 2020.
- L. Kaunitz, S. Zhong, J. Kreiner. [Beating the bookies with their own numbers](https://arxiv.org/abs/1710.02824). arXiv, 2017.
- H. S. Shin. Measuring the incidence of insider trading in a market for state-contingent claims. *Economic Journal*, 1993.
- E. Štrumbelj. On determining probability forecasts from betting odds. *Int. J. Forecasting*, 2014.
- Q. Sun, S. Boyd. [Distributional Robust Kelly Gambling](https://arxiv.org/abs/1812.10371). arXiv, 2018.
- M. Uhrín, G. Šourek, O. Hubáček, F. Železný. [Optimal sports betting strategies in practice](https://arxiv.org/abs/2107.08827). *IMA J. Management Mathematics*, 2021.
- C. Walsh, A. Joshi. [Machine learning for sports betting: accuracy or calibration?](https://arxiv.org/abs/2303.06021) *MLWA*, 2024.
- E. Wheatcroft. Forecasting football matches by predicting match statistics. *J. Sports Analytics*, 2021.
- C. Whitrow. Algorithms for optimal allocation of bets on many simultaneous events. *JRSS C*, 2007.
- D. Yushkov. [Model Edge or Model Miscalibration?](https://arxiv.org/abs/2612.08019) arXiv, 2026.
