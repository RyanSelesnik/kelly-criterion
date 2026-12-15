# Kelly criterion bet sizing

Exploring the Kelly criterion from an optimal control perspective, in Python.

- Finds the growth-optimal bet fraction by maximising expected log wealth with convex optimisation (CVXPY).
- Simulates 1,000 Monte Carlo wealth paths to compare mean and median wealth growth.
- Models an uncertain win probability with a Beta prior and shows its effect on wealth paths.

Bets are simulated (win/loss outcomes drawn from a Bernoulli distribution), not real odds.

## Run

```bash
uv sync
uv run python main.py
```

Example figures from a run are in `outputs/`.

## Notes

See `kelly.md` for the problem setup:

maximise E[log(rᵀb)] subject to 1ᵀb = 1, b ≥ 0
