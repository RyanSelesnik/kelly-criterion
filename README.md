# Kelly bet sizing on real football odds

Suppose you think a football team is slightly underpriced by a bookmaker. Bet too much and a normal losing streak wipes you out; bet too little and a small edge barely grows. This project tests both halves of that problem on 52,946 European football matches across 22 leagues (2018/19 to 2024/25): first, whether we can estimate match probabilities accurately enough to find mispriced odds at one retail bookmaker (Bet365), and second, how to size simultaneous matchday bets using convex optimisation in CVXPY.

![Multi-market flat ROI and equal-leverage simultaneous bankroll paths](outputs/multimarket_portfolio.png)

## Summary of findings

All model weights, thresholds, and shrinkage parameters are fitted on 2019/20 to 2021/22 and evaluated once on 2022/23 to 2024/25 (23,223 out-of-sample matches). Because actual match results are noisy over a few hundred bets, betting desks judge pricing skill using closing line value (CLV): how much better our bet price was than the final pre-kick-off price of the sharpest public market (Pinnacle).

- Removing the bookmaker's built-in margin the wrong way creates fake edges. Naive proportional scaling ignores that bookmakers take a larger cut on unlikely underdogs than on heavy favourites; it reported a phantom +2.1% CLV on 592 longshot bets whose true closing value was −5.0%.
- Pooling pre-match prices across the market beats Pinnacle pre-match on probability accuracy (out-of-sample log-loss 0.99657 vs 0.99662) and finds a genuine Bet365 closing edge (+1.31% CLV across 1,198 match-result bets; +3.19% on the 103 highest-edge bets).
- A model built solely from past match statistics (goals, shots on target, corners, and team ratings) improves substantially over a simple goals model (log-loss 1.0143 → 1.0083) yet still trails pre-match odds (0.9955). Public stats are already priced in.
- Spreading bets across three markets (match result, goal handicap, and over/under 2.5 goals) and sizing them jointly with risk constraints and edge shrinkage turns a flat single-market bankroll into +6.7% growth at 8.0% worst drawdown (+3.7% flat return, positive in all three test seasons). Even so, the 95% clustered return interval (−2.7% to +10.4%) still spans zero: three seasons is not enough to prove reliable profit.

## Data and setup

All odds and match statistics come from [football-data.co.uk](https://www.football-data.co.uk/englandm.php) across 22 European leagues (7 rows with corrupted odds $\le 1.0$ dropped). Season 2018/19 warms up team ratings; 2019/20–2021/22 is strictly in sample; 2022/23–2024/25 is strictly out of sample. Every bet is placed at Bet365 pre-match prices so every quote could realistically be taken at one bookmaker. Test-set Pinnacle closing odds only score bets and never choose them. Confidence intervals use matchday-clustered bootstrapping so bets on the same day are not treated as independent.

## 1. Can you estimate fair probabilities?

Decimal odds $o_i$ include the bookmaker's margin, so raw implied probabilities $1/o_i$ sum to more than 1 (typically 1.03–1.06). Simply dividing by the sum assumes the margin is spread evenly across outcomes. In reality, bookmakers pad margins more heavily on longshots than on favourites, so proportional scaling overestimates longshot probabilities by roughly two percentage points. The Power method ([Clarke, Kovalchik and Ingram, 2017](https://doi.org/10.11648/j.ajss.20170506.12)) corrects this by raising each implied probability to a single exponent $k \ge 1$ so they sum to one:

```math
\sum_{i} \left(\frac{1}{o_i}\right)^k = 1, \qquad \hat\pi_i = \left(\frac{1}{o_i}\right)^k.
```

In plain terms: raising probabilities to a power $k > 1$ shrinks unlikely longshots more than heavy favourites, matching empirical win rates far more closely.

Pinnacle is the sharpest single bookmaker, yet the rest of the market still contains useful signal — in training data, Pinnacle's closing line moves about a third of the way toward the market average before kick-off. A 10-parameter consensus model combines margin-free pre-match odds from Pinnacle (`0.51`), the market average (`0.38`), Bet365 (`0.06`), and the market maximum (`0.06`), along with pre-match handicap and total-goals spreads:

```math
\log \tilde p_c = a_c + \sum_{m} w_m \log p_c^{(m)} + \text{cross-market spreads}, \qquad w_m \ge 0.
```

In plain terms: we only treat a Bet365 price as stale when Pinnacle, the broader market, and related markets agree that Bet365 is out of line.

![Favourite-longshot bias audit and out-of-sample log-loss](outputs/flb_devigging_audit.png)

Across 23,223 out-of-sample matches, this cross-market consensus beats Pinnacle pre-match on log-loss (`0.99657` vs `0.99662` Power / `0.99707` proportional), Brier score (`0.59559`), and calibration error (`0.00917`).

Scoring Bet365 match-result bets against Power-adjusted closing odds exposes the proportional-scaling error. The old proportional rule (`EV > 5%`) hunted extreme longshots (average odds 8.57) with −5.04% true closing value. Switching to the cross-market consensus flips closing value to +1.31% across 1,198 bets (average odds 3.48, flat return +5.4%) and +3.19% on the 103 bets above the in-sample chosen 3% threshold (where small-sample variance still dominates realised returns).

![Out-of-sample CLV and return across 22 leagues](outputs/edge_all_leagues.png)

## 2. Can a statistics model beat the market?

To see whether match history carries information the market misses, [`kelly/model.py`](kelly/model.py) builds strictly causal weekly predictions using no current-match odds — upgrading from a simple Poisson goals model to a low-score-adjusted goals model ([Dixon and Coles, 1997](https://doi.org/10.1111/1467-9876.00065)), shots-on-target rates, dynamic attacking/defensive ratings on shots and corners ([Wheatcroft, 2021](https://doi.org/10.3233/JSA-200462)), and home/away team ratings ([Constantinou and Fenton, 2013](https://doi.org/10.1515/jqas-2012-0036)).

Across 21,772 out-of-sample matches with sufficient team history, adding shots, corners, and ratings cuts log-loss from `1.0143` to `1.0083` (+130 nats of log-likelihood), reduces calibration error by 32%, and fixes draw underprediction (`24.5%` → `25.8%` vs `26.0%` actual). Still, it remains well behind pre-match odds (`0.9955`). Both a price-controlled regression ([Yushkov, 2026](https://arxiv.org/abs/2612.08019), model weight `+0.019`) and retraining directly with a market-decorrelation loss ([Hubáček, Šourek and Železný, 2020](https://arxiv.org/abs/2010.12508), CLV `−7.9%`) confirm that public match statistics are already priced into bookmaker odds.

![Fundamental model ablation and Winner's Curse shrinkage](outputs/model_ablation_and_winners_curse.png)

Even with the cross-market consensus, filtering for bets where our estimate beats the bookmaker ($\hat p \cdot o > 1$) systematically picks matches where our estimate was too optimistic ("Winner's Curse"). Fitting realised closing value against predicted expected value in sample gives a simple linear shrinkage factor ([Baker and McHale, 2013](https://doi.org/10.1287/deca.2013.0271)) applied before sizing:

```math
\mathbb{E}[\text{CLV} \mid \text{EV} > 0] = a + b\,\text{EV} \qquad (b = 0.53\text{ on match results}).
```

In plain terms: before deciding how much to stake, we discount apparent edges by roughly half to account for estimation noise.

## 3. How much should you bet?

On a matchday with $k$ simultaneous matches and joint outcomes $i = 1, \dots, n$ with probabilities $\pi_i$, a bet vector $b \succeq 0$ ($\mathbf{1}^\top b = 1$) splits the bankroll across eligible outcomes and cash. If outcome $i$ happens, wealth multiplies by $r_i^\top b$, where $r_i$ pays decimal odds on winning bets, $0$ on losing bets, and $1$ on cash.

**Kelly** maximises expected log-wealth growth:

```math
\begin{aligned}
\underset{b}{\text{maximise}} \quad & \sum_{i=1}^{n} \pi_i \log\left(r_i^\top b\right) \\
\text{subject to} \quad & \mathbf{1}^\top b = 1, \quad b \succeq 0.
\end{aligned}
```

In plain terms: maximising log wealth grows the bankroll at the fastest sustainable rate while automatically forbidding bets that risk going broke. **Fractional Kelly** scales the risky stakes by a constant $f \in (0, 1)$ and keeps the rest in cash.

**Risk-constrained Kelly** ([Busseti, Ryu and Boyd, 2016](https://web.stanford.edu/~boyd/papers/kelly.html)) adds one convex constraint guaranteeing $\Pr(\text{wealth ever falls below } \alpha) \le \beta$ under the model probabilities:

```math
\log \sum_{i=1}^{n} \exp\left(\log \pi_i - \lambda \log\left(r_i^\top b\right)\right) \le 0,
\qquad \lambda = \frac{\log \beta}{\log \alpha}.
```

In plain terms: setting $\alpha = 0.7$ and $\beta = 0.1$ tells the optimiser to keep the probability of ever losing 30% of the bankroll below 10%.

**Distributionally robust Kelly** ([Sun and Boyd, 2018](https://arxiv.org/abs/1812.10371)) assumes our probabilities $\hat\pi$ are uncertain and maximises worst-case log growth over an uncertainty set $\Pi$ around $\hat\pi$ (implemented in [`kelly/sizing.py`](kelly/sizing.py) for box, Euclidean-ball, and KL-divergence sets):

```math
\underset{b}{\text{maximise}} \quad \min_{\pi \in \Pi} \sum_{i=1}^{n} \pi_i \log\left(r_i^\top b\right).
```

In plain terms: it chooses stakes that still grow wealth even if true probabilities shift against us within a tolerance ball.

Across 22 leagues, up to 129 matches kick off on one day (71 at the exact same minute), so enumerating all $3^k$ joint outcomes is impossible. Following [Whitrow (2007)](https://academic.oup.com/jrsssc/article/56/5/607/7112841), we enumerate exact states when $k \le 6$ and use stratified Monte Carlo sampling ($2{,}048$ joint scenarios) on busier days, ensuring we never reuse unsettled cash intraday. In [`kelly/multimarket.py`](kelly/multimarket.py), match results, goal handicaps (including quarter- and whole-goal push rules), and over/under 2.5 goals are sized jointly while accounting for within-match correlation so no match is double-bet.

| Out-of-sample simultaneous portfolio (2022/23–2024/25) | Bets | Final bankroll | Worst drawdown | Resample 5th–95th |
|---|---:|---:|---:|---|
| Match result only, shrunk 0.25× Kelly | 796 | 0.980 | 3.2% | 0.962–1.001 |
| Three markets, shrunk 0.25× Kelly | 1,404 | 1.062 | 7.5% | 1.006–1.104 |
| Three markets, shrunk risk-constrained ($\alpha = 0.7, \beta = 0.1$) | 1,404 | 1.067 | 8.0% | 1.007–1.113 |
| Three markets, shrunk 0.5× Kelly | 1,405 | 1.119 | 14.7% | 1.005–1.210 |
| Three markets, unshrunk full Kelly | 1,720 | 1.364 | 42.4% | 0.988–1.790 |

To benchmark sizing methods cleanly on exact matchday portfolios, [`kelly/benchmark.py`](kelly/benchmark.py) follows [Uhrín, Šourek, Hubáček and Železný (2021)](https://arxiv.org/abs/2107.08827) on the Premier League: tune each strategy's parameter in sample, then run 1,000 shuffled test runs dropping 10% of matchdays. Every Kelly variant survives cleanly around `1.00–1.03`; unscaled max Sharpe ($\mu^\top b / \sqrt{b^\top \Sigma b}$, which puts 100% of bankroll at risk with no cash cushion) goes bankrupt in every run.

![Benchmark of seven betting strategies](outputs/benchmark_strategies.png)

## Limits and what did not work

- **Best price across all bookmakers:** combining the highest price across every bookmaker created synthetic arbitrages in 27–47% of matches and fake risk-free profits. Restricting execution to Bet365 removed it.
- **Uniform-radius robust Kelly:** fixed-radius uncertainty sets acted as a harsh filter that threw away diversified 2–5% edges and concentrated stakes in extreme outliers.
- **Real-world friction:** Bet365 prices come from a single pre-match snapshot, soft bookmakers restrict winning accounts ([Kaunitz, Zhong and Kreiner, 2017](https://arxiv.org/abs/1710.02824)), and three seasons remain too short to statistically confirm profitability from a ~1.3% closing edge.

## Run

```bash
uv sync
uv run python -m kelly.backtest     # Premier League edge and simultaneous sizing (~10 s)
uv run python -m kelly.benchmark    # 7-strategy benchmark (~15 s)
uv run python -m kelly.leagues      # 22 leagues: margin removal, consensus, stats model (~20 s cached)
uv run python -m kelly.multimarket  # 3-market correlated simultaneous portfolio (~20 s)
```

| File | Role |
|---|---|
| [`kelly/data.py`](kelly/data.py) | Odds loading/cleaning, Power/Shin/proportional margin removal, exact $3^k$ matchdays |
| [`kelly/sizing.py`](kelly/sizing.py) | Kelly, risk-constrained, box/KL/Euclidean robust, max Sharpe, Monte Carlo simultaneous sizing |
| [`kelly/evaluate.py`](kelly/evaluate.py) | Clustered bootstrap intervals, scoring rules, price-controlled test, edge shrinkage |
| [`kelly/model.py`](kelly/model.py) | Poisson, Dixon-Coles, shots-on-target, pi-ratings, GAP ratings, decorrelation, consensus |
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
