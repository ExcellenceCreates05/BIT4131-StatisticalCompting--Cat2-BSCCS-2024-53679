"""Topic 20: Bootstrap resampling for a mean."""

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from project_utils import save_figure


rng = np.random.default_rng(2024)
data = rng.normal(50, 10, 60)
n_boot = 5_000
boot_means = np.array([
    rng.choice(data, size=len(data), replace=True).mean()
    for _ in range(n_boot)
])

bootstrap_se = boot_means.std(ddof=1)
bootstrap_ci = np.percentile(boot_means, [2.5, 97.5])
conventional_ci = stats.t.interval(
    0.95,
    df=len(data) - 1,
    loc=data.mean(),
    scale=stats.sem(data),
)

print(f"Bootstrap SE of mean: {bootstrap_se:.3f}")
print(f"95% bootstrap percentile CI: ({bootstrap_ci[0]:.3f}, {bootstrap_ci[1]:.3f})")
print(f"95% conventional t CI: ({conventional_ci[0]:.3f}, {conventional_ci[1]:.3f})")

figure, ax = plt.subplots(figsize=(9, 5))
ax.hist(boot_means, bins=40, density=True, alpha=0.75)
ax.axvline(bootstrap_ci[0], color="red", linestyle="--", label="Bootstrap lower")
ax.axvline(bootstrap_ci[1], color="red", linestyle="--", label="Bootstrap upper")
ax.axvline(data.mean(), color="black", linestyle="-", label="Sample mean")
ax.set(title="Bootstrap Distribution of the Mean",
       xlabel="Bootstrap sample mean", ylabel="Density")
ax.legend()
print("Saved:", save_figure("20_bootstrap.png", figure))
print("\nInterpretation:")
print("Bootstrap resampling is sampling with replacement from the observed "
      "sample. Its interval approximates sampling uncertainty and can be "
      "compared with the conventional t interval.")
