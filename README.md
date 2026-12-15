# Kelly bet sizing on real football odds

If you think a football team is underpriced by a bookmaker, two questions follow: **are your probabilities actually better than the price**, and **how much of your bankroll should you risk**? This project tests both on 52,946 European matches across 22 leagues (2018/19–2024/25), placing bets at one retail bookmaker (Bet365) and sizing simultaneous matchdays with convex optimisation in CVXPY.

![Multi-market flat ROI and equal-leverage simultaneous bankroll paths](outputs/multimarket_portfolio.png)

**Setup:** 2018/19 warms up team ratings, 2019/20–2021/22 fits all weights and thresholds, and 2022/23–2024/25 (23,223 matches) is strictly out of sample. Because match results are noisy over a few hundred bets, pricing skill is scored by closing line value (CLV): how much our bet price beats Pinnacle's final pre-kick-off price. Test closing odds only score bets and never choose them.

**Key findings (out of sample):**
- **Margin removal matters.** Dividing odds proportionally overstates longshots and turned a true `−5.0%` CLV into a fake `+2.1%` CLV. Switching to Power margin removal exposes and fixes the bias.
- **Pooling the market beats Pinnacle pre-match.** A 10-parameter consensus over pre-match odds achieves lower log-loss (`0.99657` vs `0.99662`) and finds a real Bet365 closing edge (`+1.31%` CLV on 1,198 match-result bets).
- **Match stats alone do not beat the odds.** Adding Dixon-Coles low-score adjustments, shots on target, corners, and team ratings cuts log-loss from `1.0143` to `1.0083`, yet still trails pre-match odds (`0.9955`).
- **Multi-market diversification + shrinkage + risk constraints work best.** Sizing match results, Asian Handicap, and Over/Under 2.5 jointly with edge shrinkage and a drawdown constraint grows the bankroll `+6.7%` (`1.067`) at `8.0%` worst drawdown (`+3.7%` flat ROI across all three seasons, though the clustered 95% CI `−2.7%` to `+10.4%` still crosses zero).

## 1. Estimating fair probabilities

Bookmakers pad margins more heavily on longshots than on favourites. The Power method ([Clarke, Kovalchik and Ingram, 2017](https://doi.org/10.11648/j.ajss.20170506.12)) corrects this by solving for one exponent $k \ge 1$ so the adjusted probabilities sum to one, shrinking longshots more than favourites:

```math
\sum_{i} \left(\frac{1}{o_i}\right)^k = 1, \qquad \hat\pi_i = \left(\frac{1}{o_i}\right)^k.
```

Because Pinnacle's closing line moves about a third of the way toward the broader market before kick-off, a 10-parameter log-linear consensus pools Power-adjusted pre-match odds from Pinnacle (`0.51`), the market average (`0.38`), Bet365 (`0.06`), and the market max (`0.06`), plus pre-match handicap and total-goals spreads:

```math
\log \tilde p_c = a_c + \sum_{m} w_m \log p_c^{(m)} + \text{cross-market spreads}, \qquad w_m \ge 0.
```

![Favourite-longshot bias audit and out-of-sample log-loss](outputs/flb_devigging_audit.png)

Across 23,223 test matches, this consensus beats Pinnacle pre-match on log-loss (`0.99657`), Brier score (`0.59559`), and calibration error (`0.00917`). Scored against Power-adjusted closing odds, the old proportional rule (`EV > 5%`) had `−5.04%` true CLV on longshots (average odds `8.57`), while the consensus flips CLV to `+1.31%` (`EV > 0%`, 1,198 bets) and `+3.19%` (`EV > 3%`, 103 bets).

![Out-of-sample CLV and return across 22 leagues](outputs/edge_all_leagues.png)

## 2. Match statistics vs the market (and Winner's Curse)

A walk-forward stats model using no current-match odds — combining low-score Poisson goals ([Dixon and Coles, 1997](https://doi.org/10.1111/1467-9876.00065)), shots on target, attacking/defensive ratings on shots and corners ([Wheatcroft, 2021](https://doi.org/10.3233/JSA-200462)), and home/away pi-ratings ([Constantinou and Fenton, 2013](https://doi.org/10.1515/jqas-2012-0036)) — cuts out-of-sample log-loss from `1.0143` to `1.0083` (+130 nats) and fixes draw underprediction (`24.5%` → `25.8%` vs `26.0%` actual). Still, it trails pre-match odds (`0.9955`), adds negligible weight (`+0.019`) in a price-controlled regression ([Yushkov, 2026](https://arxiv.org/abs/2612.08019)), and loses `−7.9%` CLV even under market-decorrelation training ([Hubáček, Šourek and Železný, 2020](https://arxiv.org/abs/2010.12508)).

![Fundamental model ablation and Winner's Curse shrinkage](outputs/model_ablation_and_winners_curse.png)

Even with the market consensus, filtering for $\hat p \cdot o > 1$ selects upward estimation errors ("Winner's Curse"). We fit a linear shrinkage factor in sample ([Baker and McHale, 2013](https://doi.org/10.1287/deca.2013.0271)) to discount apparent edges by roughly half before sizing:

```math
\mathbb{E}[\text{CLV} \mid \text{EV} > 0] = a + b\,\text{EV} \qquad (b = 0.53\text{ on match results}).
```

## 3. Sizing simultaneous bets

On a matchday with joint outcome states $i = 1, \dots, n$ and probabilities $\pi_i$, a bet vector $b \succeq 0$ ($\mathbf{1}^\top b = 1$) splits bankroll across outcomes and cash, multiplying wealth by $r_i^\top b$ in state $i$.

**Kelly** maximises expected log-wealth growth, balancing speed of compounding against ruin:

```math
\begin{aligned}
\underset{b}{\text{maximise}} \quad & \sum_{i=1}^{n} \pi_i \log\left(r_i^\top b\right) \\
\text{subject to} \quad & \mathbf{1}^\top b = 1, \quad b \succeq 0.
\end{aligned}
```

**Risk-constrained Kelly** ([Busseti, Ryu and Boyd, 2016](https://web.stanford.edu/~boyd/papers/kelly.html)) adds one convex constraint so $\Pr(\text{wealth ever falls below } \alpha) \le \beta$ (e.g. $\alpha = 0.7, \beta = 0.1$ caps the chance of a 30% drawdown at 10%):

```math
\log \sum_{i=1}^{n} \exp\left(\log \pi_i - \lambda \log\left(r_i^\top b\right)\right) \le 0,
\qquad \lambda = \frac{\log \beta}{\log \alpha}.
```

**Distributionally robust Kelly** ([Sun and Boyd, 2018](https://arxiv.org/abs/1812.10371)) maximises worst-case growth over an uncertainty set $\Pi$ around $\hat\pi$ (implemented for box, Euclidean-ball, and KL-divergence sets):

```math
\underset{b}{\text{maximise}} \quad \min_{\pi \in \Pi} \sum_{i=1}^{n} \pi_i \log\left(r_i^\top b\right).
```

Because up to 129 matches occur on one day across 22 leagues ($3^{129}$ states), we enumerate exact states for $k \le 6$ and use stratified Monte Carlo sampling ($2{,}048$ correlated scenarios) on busier days ([Whitrow, 2007](https://academic.oup.com/jrsssc/article/56/5/607/7112841)), sizing match results, goal handicaps, and over/under 2.5 goals jointly without double-betting a match.

| Out-of-sample simultaneous portfolio (2022/23–2024/25) | Bets | Final bankroll | Worst drawdown | Resample 5th–95th |
|---|---:|---:|---:|---|
| Match result only, shrunk 0.25× Kelly | 796 | 0.980 | 3.2% | 0.962–1.001 |
| Three markets, shrunk 0.25× Kelly | 1,404 | 1.062 | 7.5% | 1.006–1.104 |
| Three markets, shrunk risk-constrained ($\alpha = 0.7, \beta = 0.1$) | 1,404 | 1.067 | 8.0% | 1.007–1.113 |
| Three markets, shrunk 0.5× Kelly | 1,405 | 1.119 | 14.7% | 1.005–1.210 |
| Three markets, unshrunk full Kelly | 1,720 | 1.364 | 42.4% | 0.988–1.790 |

Following [Uhrín et al. (2021)](https://arxiv.org/abs/2107.08827) on exact Premier League matchday portfolios (1,000 shuffled test runs dropping 10% of days), every Kelly variant survives cleanly around `1.00–1.03`, while unscaled max Sharpe ($\mu^\top b / \sqrt{b^\top \Sigma b}$, zero cash) goes bankrupt in every run.

![Benchmark of seven betting strategies](outputs/benchmark_strategies.png)

## Limits

- **No synthetic arbitrage:** best-price-across-bookmakers created fake arbitrages in 27–47% of matches and was discarded in favour of single-bookmaker Bet365 odds.
- **Robust balls over-filter:** fixed-radius uncertainty sets discarded diversified 2–5% edges and concentrated risk in extreme outliers.
- **Execution reality:** Bet365 odds are a single pre-match snapshot, soft bookmakers restrict winning accounts ([Kaunitz, Zhong and Kreiner, 2017](https://arxiv.org/abs/1710.02824)), and three seasons remain too short to prove profitability from a ~1.3% edge.

## Run

```bash
uv sync
uv run python -m kelly.backtest     # Premier League edge and sizing (~10 s)
uv run python -m kelly.benchmark    # 7-strategy benchmark (~15 s)
uv run python -m kelly.leagues      # 22 leagues: devigging, consensus, stats model (~20 s cached)
uv run python -m kelly.multimarket  # 3-market correlated simultaneous portfolio (~20 s)
```

Code layout: [`data.py`](kelly/data.py) (odds loading, Power/Shin/proportional margin removal), [`model.py`](kelly/model.py) (Dixon-Coles, shots, pi/GAP ratings, consensus), [`sizing.py`](kelly/sizing.py) (Kelly, risk-constrained, box/KL/Euclidean robust, max Sharpe, Whitrow SAA), [`evaluate.py`](kelly/evaluate.py) (clustered CIs, scoring rules, Winner's Curse shrinkage), [`plots.py`](kelly/plots.py) (Tufte figures), and the four experiment scripts above. Data © [football-data.co.uk](https://www.football-data.co.uk/englandm.php).

## References

- Baker & McHale (2013), *Optimal Betting Under Parameter Uncertainty*, Decision Analysis.
- Busseti, Ryu & Boyd (2016), [*Risk-Constrained Kelly Gambling*](https://web.stanford.edu/~boyd/papers/kelly.html), Journal of Investing.
- Clarke, Kovalchik & Ingram (2017), *Adjusting Bookmaker's Odds to Allow for Overround*, Am. J. Sports Science.
- Constantinou & Fenton (2013), *Dynamic pi-ratings for football*, JQAS; Dixon & Coles (1997), *JRSS C*; Wheatcroft (2021), *J. Sports Analytics*.
- Hubáček, Šourek & Železný (2020), [*Beating the market with a bad predictive model*](https://arxiv.org/abs/2010.12508), arXiv.
- Kaunitz, Zhong & Kreiner (2017), [*Beating the bookies with their own numbers*](https://arxiv.org/abs/1710.02824), arXiv.
- Shin (1993), *Economic Journal*; Štrumbelj (2014), *Int. J. Forecasting*.
- Sun & Boyd (2018), [*Distributional Robust Kelly Gambling*](https://arxiv.org/abs/1812.10371), arXiv.
- Uhrín, Šourek, Hubáček & Železný (2021), [*Optimal sports betting strategies in practice*](https://arxiv.org/abs/2107.08827), IMA J. Management Math.
- Walsh & Joshi (2024), [*Accuracy or calibration?*](https://arxiv.org/abs/2303.06021), MLWA; Whitrow (2007), *JRSS C*; Yushkov (2026), [*Model Edge or Model Miscalibration?*](https://arxiv.org/abs/2612.08019), arXiv.
