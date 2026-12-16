# Kelly bet sizing on real football odds

If you think a football team is underpriced by a bookmaker, two questions follow: **are your probabilities better than the price**, and **how much of your bankroll should you risk**? This project tests both on 52,946 European matches across 22 leagues (2018/19–2024/25), placing bets at one retail bookmaker (Bet365) and sizing simultaneous matchdays with convex optimisation in CVXPY.

![Simple 60/40 three-market Kelly beats fitted models and single-market baselines](outputs/multimarket_portfolio.png)

**Setup and benchmarks:** 2018/19 warms up team ratings, 2019/20–2021/22 fits all parameters, and 2022/23–2024/25 (23,223 matches) is strictly out of sample. Every strategy is judged against three clear benchmarks:
1. **Random Bet365 bet:** `−7.7%` average return per bet across all 69,669 test outcomes (the house edge you start behind).
2. **Single-market baseline:** betting match results (`1X2`) alone (`−0.7%/yr`, final `0.980` under shrunk `0.25×` Kelly).
3. **Pinnacle's closing line:** the sharpest public pre-kick-off price, used to score closing line value (CLV — how much better our bet price was than the close) because actual match results are noisy over a few hundred bets. Test closing odds only score bets and never choose them.

**Key findings (out of sample, 2022/23–2024/25):**
- **Margin removal matters.** Proportional scaling ignores favourite-longshot bias and turned a true `−5.0%` CLV into a fake `+2.1%` CLV. Power margin removal fixes it.
- **Pooling the market beats Pinnacle pre-match.** Blending Pinnacle with the broader market improves out-of-sample log-loss (`0.99657` vs `0.99662`) and finds a real Bet365 closing edge (`+1.0%` to `+1.3%` CLV).
- **Public match stats do not beat the odds.** Adding Dixon-Coles goals, shots on target, corners, and team ratings cuts log-loss from `1.0143` to `1.0083`, yet still trails pre-match odds (`0.9955`).
- **Simple beats complex.** Across all three markets (match result, Asian Handicap, Over/Under 2.5), a **zero-parameter 60/40 Power blend + closed-form Kelly** averages **`+6.4%` return per bet** (`+1.03%` CLV) and compounds **`+2.8%/yr`** (`1.085`, `4.7%` max drawdown at `0.125×` Kelly) to **`+5.4%/yr`** (`1.170`, `9.2%` DD at `0.25×` Kelly), beating both the 18-parameter convex pipeline (`+2.2%/yr`) and an 18-model deep ensemble. Even so, the clustered 95% flat ROI interval (`−0.1%` to `+13.1%`) still just touches zero.

## 1. Fair probabilities

Bookmakers pad margins more on longshots than on favourites. The Power method ([Clarke, Kovalchik and Ingram, 2017](https://doi.org/10.11648/j.ajss.20170506.12)) corrects this by solving for a single exponent $k \ge 1$:

```math
\sum_{i} \left(\frac{1}{o_i}\right)^k = 1, \qquad \hat\pi_i = \left(\frac{1}{o_i}\right)^k.
```

Because Pinnacle's closing line moves about a third of the way toward the broader market before kick-off, pooling Power-adjusted pre-match odds from Pinnacle (`0.51`), the market average (`0.38`), Bet365 (`0.06`), and the market max (`0.06`) plus handicap/totals spreads beats Pinnacle pre-match on log-loss (`0.99657`), Brier score (`0.59559`), and calibration (`0.00917`):

```math
\log \tilde p_c = a_c + \sum_{m} w_m \log p_c^{(m)} + \text{cross-market spreads}, \qquad w_m \ge 0.
```

![Favourite-longshot bias audit and out-of-sample log-loss](outputs/flb_devigging_audit.png)

Scored against Power-adjusted closing odds, the old proportional rule (`EV > 5%`) had `−5.04%` true CLV on longshots (average odds `8.57`), while the consensus flips CLV to `+1.31%` (`EV > 0%`, 1,198 bets) and `+3.19%` (`EV > 3%`, 103 bets).

![Out-of-sample CLV and return across 22 leagues](outputs/edge_all_leagues.png)

## 2. Match stats vs the market (and Winner's Curse)

A walk-forward model using no current-match odds — Dixon-Coles goals, shots on target, GAP ratings on shots/corners, and pi-ratings — cuts out-of-sample log-loss from `1.0143` to `1.0083` (+130 nats) and fixes draw underprediction (`24.5%` → `25.8%` vs `26.0%` actual). Still, it trails pre-match odds (`0.9955`), gets negligible weight (`+0.019`) in a price-controlled regression ([Yushkov, 2026](https://arxiv.org/abs/2612.08019)), and loses `−7.9%` CLV even under market-decorrelation training ([Hubáček et al., 2020](https://arxiv.org/abs/2010.12508)).

![Fundamental model ablation and Winner's Curse shrinkage](outputs/model_ablation_and_winners_curse.png)

Even with market probabilities, filtering for $\hat p \cdot o > 1$ selects upward estimation errors ("Winner's Curse"). Regressing realised CLV on predicted EV in sample discounts apparent edges by roughly half before sizing ([Baker and McHale, 2013](https://doi.org/10.1287/deca.2013.0271)):

```math
\mathbb{E}[\text{CLV} \mid \text{EV} > 0] = a + b\,\text{EV} \qquad (b = 0.53\text{ on match results}).
```

## 3. Sizing simultaneous bets

On a matchday with joint outcome states $i = 1, \dots, n$ and probabilities $\pi_i$, a bet vector $b \succeq 0$ ($\mathbf{1}^\top b = 1$) splits bankroll across outcomes and cash, multiplying wealth by $r_i^\top b$ in state $i$.

**Kelly** maximises expected log-wealth growth:

```math
\underset{b}{\text{maximise}} \quad \sum_{i=1}^{n} \pi_i \log\left(r_i^\top b\right)
\qquad \text{subject to} \quad \mathbf{1}^\top b = 1, \quad b \succeq 0.
```

**Risk-constrained Kelly** ([Busseti, Ryu and Boyd, 2016](https://web.stanford.edu/~boyd/papers/kelly.html)) adds one convex constraint bounding $\Pr(\text{wealth ever falls below } \alpha) \le \beta$:

```math
\log \sum_{i=1}^{n} \exp\left(\log \pi_i - \lambda \log\left(r_i^\top b\right)\right) \le 0,
\qquad \lambda = \frac{\log \beta}{\log \alpha}.
```

**Distributionally robust Kelly** ([Sun and Boyd, 2018](https://arxiv.org/abs/1812.10371)) maximises worst-case growth over an uncertainty set $\Pi$ around $\hat\pi$ (box, Euclidean ball, and KL divergence):

```math
\underset{b}{\text{maximise}} \quad \min_{\pi \in \Pi} \sum_{i=1}^{n} \pi_i \log\left(r_i^\top b\right).
```

Across 22 leagues, up to 129 matches occur on one day, so we enumerate exact $3^k$ states for $k \le 6$ and use stratified Monte Carlo sampling ($2{,}048$ correlated scenarios) on busier days ([Whitrow, 2007](https://academic.oup.com/jrsssc/article/56/5/607/7112841)).

**The winning method (3 lines, 0 fitted parameters):** stripping out all fitted weights and Monte Carlo optimisation leaves a fixed 60/40 Power blend of Pinnacle and the market average across all three markets, sized with closed-form fractional Kelly (daily stake capped at 50%):

```math
\hat p_c = 0.6\,p_c^{\text{PS}} + 0.4\,p_c^{\text{Avg}},
\qquad b_j = f \cdot \frac{\hat p_j o_j - 1}{o_j - 1}.
```

| Out-of-sample strategy (2022/23–2024/25, Bet365) | Params | Bets | Flat ROI / bet | CLV | 3-yr final | Annualised | Max DD |
|---|---:|---:|---:|---:|---:|---:|---:|
| *Benchmark: random Bet365 1X2 bet* | 0 | 69,669 | `−7.7%` | — | — | — | — |
| *Baseline: 1X2 only, shrunk 0.25× Kelly* | 12 | 796 | `+5.4%` | `+1.31%` | `0.980` | `−0.7%/yr` | `3.2%` |
| Fitted 3-market, shrunk 0.25× Kelly (SAA) | 18 | 1,404 | `+3.7%` | `+1.32%` | `1.062` | `+2.0%/yr` | `7.5%` |
| Fitted 3-market, risk-constrained ($\alpha = 0.7$) | 18 | 1,404 | `+3.7%` | `+1.32%` | `1.067` | `+2.2%/yr` | `8.0%` |
| **Winner: 60/40 Power + closed-form 0.125× Kelly** | **0** | **1,884** | **`+6.4%`** | **`+1.03%`** | **`1.085`** | **`+2.8%/yr`** | **`4.7%`** |
| **Winner: 60/40 Power + closed-form 0.25× Kelly** | **0** | **1,884** | **`+6.4%`** | **`+1.03%`** | **`1.170`** | **`+5.4%/yr`** | **`9.2%`** |

**Why the simple 60/40 rule wins:**
- **No favourite-longshot distortion:** Power margin removal removes the ~2 pp longshot bias that wrecks proportional rules.
- **No parameter drift:** blending Pinnacle and the market average 60/40 cancels single-bookmaker noise without fitting intercepts or cross-market slopes that shift across seasons (beating both the 18-parameter convex model and an 18-model deep ensemble).
- **Turnover + tiny stakes:** adding ~`1.97` Asian Handicap and Over/Under 2.5 bets doubles volume (`~630` bets/season) while lowering odds variance, and at `~0.3%–0.8%` stake per bet closed-form fractional Kelly matches joint simultaneous convex Kelly almost identically.

On exact Premier League matchday portfolios ([Uhrín et al., 2021](https://arxiv.org/abs/2107.08827), 1,000 shuffled runs dropping 10% of days), every Kelly variant survives cleanly around `1.00–1.03`, whereas unscaled max Sharpe ($\mu^\top b / \sqrt{b^\top \Sigma b}$, zero cash) goes bankrupt in every run.

![Benchmark of seven betting strategies](outputs/benchmark_strategies.png)

## Limits

Best-price-across-bookmakers created synthetic arbitrages in 27–47% of matches and was discarded. Uniform-radius robust Kelly discarded diversified 2–5% edges and concentrated risk in outliers. In practice, Bet365 odds are a single pre-match snapshot, soft bookmakers restrict winning accounts ([Kaunitz et al., 2017](https://arxiv.org/abs/1710.02824)), and three seasons remain too short to statistically prove profitability from a ~1% closing edge.

## Run

```bash
uv sync
uv run python -m kelly.backtest     # Premier League edge and sizing (~10 s)
uv run python -m kelly.benchmark    # 7-strategy benchmark (~15 s)
uv run python -m kelly.leagues      # 22 leagues: margin removal, consensus, stats model (~20 s cached)
uv run python -m kelly.multimarket  # 3-market portfolio + zero-parameter 60/40 benchmark (~20 s)
```

Code: [`data.py`](kelly/data.py), [`model.py`](kelly/model.py), [`sizing.py`](kelly/sizing.py), [`evaluate.py`](kelly/evaluate.py), [`plots.py`](kelly/plots.py), and the four scripts above. Data © [football-data.co.uk](https://www.football-data.co.uk/englandm.php).

## References

- Baker & McHale (2013), *Decision Analysis*; Busseti, Ryu & Boyd (2016), [*Journal of Investing*](https://web.stanford.edu/~boyd/papers/kelly.html); Sun & Boyd (2018), [*arXiv:1812.10371*](https://arxiv.org/abs/1812.10371).
- Clarke, Kovalchik & Ingram (2017), *Am. J. Sports Science*; Shin (1993), *Economic Journal*; Štrumbelj (2014), *Int. J. Forecasting*.
- Dixon & Coles (1997), *JRSS C*; Constantinou & Fenton (2013), *JQAS*; Wheatcroft (2021), *J. Sports Analytics*.
- Hubáček, Šourek & Železný (2020), [*arXiv:2010.12508*](https://arxiv.org/abs/2010.12508); Kaunitz, Zhong & Kreiner (2017), [*arXiv:1710.02824*](https://arxiv.org/abs/1710.02824); Uhrín et al. (2021), [*arXiv:2107.08827*](https://arxiv.org/abs/2107.08827).
- Walsh & Joshi (2024), [*arXiv:2303.06021*](https://arxiv.org/abs/2303.06021); Whitrow (2007), *JRSS C*; Yushkov (2026), [*arXiv:2612.08019*](https://arxiv.org/abs/2612.08019).
