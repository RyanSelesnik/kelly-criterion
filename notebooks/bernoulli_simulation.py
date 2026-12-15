# %%
import cvxpy as cp
import numpy as np
import matplotlib.pyplot as plt

# %% [markdown]

# we want to maximise out long term growth rate
# subject to some constraints

# 1. What is the cost function?
# 2. What are the constraints?

## Cost
# E(log r.T b)

# Where b in R^n is the vector of portfolio weights and r in R^n_+ is the vector
# of returns

## Constraints
#  1^T b = 1
# b >= 0


# how do we measure r?
# what is teh data generating process for r?

# let X be a real number for now and let it represnet ouw ealth
# let b be a real number for now and let it represent the fraction of our wealth
# we invest in the risky asset
# let r be a real number for now and let it represent the return of the risky
# asset and r ~ 2 * Bernoulli(p) - 1
# our dynamics are then
# X_{t+1} = X_t + b * r
# so the solution to this is
# X_t = X_0 + sum_{i=1}^t b_i * r_i

# now if we have some feedback
# X_{t+1} = X_t + (b_t * X_t) * r_t
# which gives
# X_{t+1} = (1 + b_t * r_t) * X_t
# which gives
# X_t = X_0 * (1 + b_1 * r_1)^t

# %%
n = 100
p = 0.6
b_opt = cp.Variable()
r_param = cp.Parameter(n - 1)
r_expr = 2 * r_param - 1
growth_rate = cp.sum(cp.log(1 + b_opt * r_expr)) / (n - 1)
problem = cp.Problem(cp.Maximize(growth_rate), [b_opt >= 0, b_opt <= 1])
r_param.value = 2 * np.random.binomial(1, p, size=n - 1) - 1
problem.solve()
optimal_b = b_opt.value

X = np.zeros(n)
X[0] = 1
X[1:] = X[0] * np.cumprod(1 + optimal_b * r_param.value)

plt.plot(X)
plt.xlabel("Time")
plt.ylabel("Wealth")
plt.title(f"Kelly Criterion Simulation (b={optimal_b:.3f})")
plt.show()

# %%
# Lets redo this by looking at all paths in a vectorized way
n = 100
p = 0.7
num_realizations = 1000
X = np.zeros((num_realizations, n))
X[:, 0] = 1
b = 0.2
for t in range(1, n):
    r = 2 * np.random.binomial(1, p, size=num_realizations) - 1
    X[:, t] = X[:, t - 1] * (1 + b * r)
    
mean_X = np.mean(X, axis=0)
median_X = np.median(X, axis=0)

plt.semilogy(X.T, alpha=0.01, color='gray')
plt.semilogy(median_X,  label="Median Wealth", linewidth=2)
plt.semilogy(mean_X,  label="Mean Wealth", linewidth=2)
plt.legend()
plt.show()


# %% now lets see when p itself has some uncertainty

x = np.linspace(0, 1, 100)
import scipy.stats as stats

# Set desired mean and concentration for Beta distribution
p = 0.7  # desired mean
c = 10   # concentration parameter (higher = more peaked)
alpha = p * c
beta = (1 - p) * c

# Plot Beta PDF
x = np.linspace(0, 1, 100)
y = stats.beta.pdf(x, alpha, beta)
plt.figure()
plt.plot(x, y, label=f"Beta({alpha:.1f}, {beta:.1f}) PDF")
plt.xlabel("x")
plt.ylabel("Density")
plt.title(f"Beta Distribution Centered at p={p}")
plt.legend()
plt.show()

# Simulate Kelly with uncertain p using Beta(p * c, (1-p) * c)
n = 100
num_realizations = 1000
X = np.zeros((num_realizations, n))
X[:, 0] = 1
b = 0.2
sampled_p = []
for t in range(1, n):
    p_t = np.random.beta(alpha, beta)
    sampled_p.append(p_t)
    r = 2 * np.random.binomial(1, p_t, size=num_realizations) - 1
    X[:, t] = X[:, t - 1] * (1 + b * r)
mean_X = np.mean(X, axis=0)
median_X = np.median(X, axis=0)
plt.semilogy(X.T, alpha=0.01, color='gray')
plt.semilogy(median_X,  label="Median Wealth", linewidth=2)
plt.semilogy(mean_X,  label="Mean Wealth", linewidth=2)
plt.legend()
plt.title(f"Kelly Simulation with Beta(p={p}, c={c}) Uncertainty")
plt.show()

# Plot histogram of sampled p_t values
plt.figure()
plt.hist(sampled_p, bins=20, density=True, alpha=0.7, label="Sampled p_t")
plt.plot(x, y, label=f"Beta({alpha:.1f}, {beta:.1f}) PDF", color='red')
plt.xlabel("p")
plt.ylabel("Density")
plt.title("Histogram of Sampled p_t vs Beta PDF")
plt.legend()
plt.show()
# ...existing code...

