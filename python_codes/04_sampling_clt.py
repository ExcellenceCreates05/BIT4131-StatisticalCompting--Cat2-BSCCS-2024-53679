"""Topic 4: Sampling distributions and the Central Limit Theorem."""

import matplotlib.pyplot as plt
import numpy as np

from project_utils import save_figure


rng = np.random.default_rng(2024)
population = rng.exponential(scale=2, size=100_000)
population_mean = population.mean()
population_sd = population.std(ddof=0)

figure, axes = plt.subplots(1, 3, figsize=(12, 4))
for ax, sample_size in zip(axes, [5, 30, 100]):
    means = np.array([
        rng.choice(population, size=sample_size).mean()
        for _ in range(2_000)
    ])
    theoretical_se = population_sd / np.sqrt(sample_size)
    empirical_se = means.std(ddof=1)
    ax.hist(means, bins=40, density=True, alpha=0.72)
    ax.axvline(means.mean(), color="red", linestyle="--",
               label=f"Mean={means.mean():.2f}")
    ax.set(title=f"n = {sample_size}",
           xlabel="Sample mean", ylabel="Density")
    ax.legend(fontsize=8)
    print(
        f"n={sample_size}: theoretical SE={theoretical_se:.3f}, "
        f"empirical SE={empirical_se:.3f}"
    )

figure.suptitle(
    f"CLT demonstration (population mean={population_mean:.2f}, "
    f"population SD={population_sd:.2f})"
)
figure.tight_layout()
print("Saved:", save_figure("04_sampling_clt.png", figure))
print("\nInterpretation:")
print("The sampling distributions become more symmetric and concentrated as n "
      "increases. Empirical standard errors converge toward sigma/sqrt(n).")
