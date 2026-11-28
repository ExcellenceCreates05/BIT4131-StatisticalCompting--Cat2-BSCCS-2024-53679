"""Topic 3: Normal, Binomial, Poisson, and Exponential distributions."""

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from project_utils import save_figure


rng = np.random.default_rng(2024)

print("Normal(0,1): P(-1 <= X <= 1) =", stats.norm.cdf(1) - stats.norm.cdf(-1))
print("Binomial(n=10,p=0.3): P(X=3) =", stats.binom.pmf(3, 10, 0.3))
print("Poisson(lambda=4): P(X=2) =", stats.poisson.pmf(2, 4))
print("Exponential(rate=0.5): P(X<=2) =", stats.expon.cdf(2, scale=1 / 0.5))

figure, axes = plt.subplots(2, 2, figsize=(11, 8))

x = np.linspace(-4, 4, 300)
axes[0, 0].plot(x, stats.norm.pdf(x), color="navy")
axes[0, 0].fill_between(x, stats.norm.pdf(x), where=(x >= -1) & (x <= 1),
                        alpha=0.25)
axes[0, 0].set(title="Normal(0, 1) PDF", xlabel="x", ylabel="Density")

x_bin = np.arange(0, 11)
axes[0, 1].stem(x_bin, stats.binom.pmf(x_bin, 10, 0.3), basefmt=" ")
axes[0, 1].set(title="Binomial(10, 0.3) PMF", xlabel="x", ylabel="Probability")

x_pois = np.arange(0, 12)
axes[1, 0].stem(x_pois, stats.poisson.pmf(x_pois, 4), basefmt=" ")
axes[1, 0].set(title="Poisson(4) PMF", xlabel="x", ylabel="Probability")

x_exp = np.linspace(0, 10, 300)
axes[1, 1].plot(x_exp, stats.expon.pdf(x_exp, scale=2), color="darkorange")
axes[1, 1].set(title="Exponential(rate=0.5) PDF",
               xlabel="x", ylabel="Density")

figure.suptitle("Common Probability Distributions")
figure.tight_layout()
print("Saved:", save_figure("03_probability_distributions.png", figure))

print("\nInterpretation:")
print("Normal and Exponential are continuous; Binomial and Poisson are discrete.")
print("The normal is symmetric, the Poisson has skew controlled by lambda, and the "
      "Exponential is right-skewed with a memoryless model.")
