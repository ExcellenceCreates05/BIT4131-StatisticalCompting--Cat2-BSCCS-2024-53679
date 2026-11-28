"""Topic 19: Mann-Whitney U and paired Wilcoxon tests."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from project_utils import save_figure


rng = np.random.default_rng(2024)
group_a = rng.exponential(2, 40)
group_b = rng.exponential(3, 40)

u_stat, p_u = stats.mannwhitneyu(
    group_a, group_b, alternative="two-sided"
)
print("Mann-Whitney U test:")
print("H0: the two independent distributions are stochastically equal.")
print(f"U = {u_stat:.1f}, p = {p_u:.4f}")
print("Parametric alternative: independent-samples t-test.")

before = rng.normal(70, 8, 30)
after = before + rng.normal(3, 4, 30)
w_stat, p_w = stats.wilcoxon(after - before, alternative="two-sided")

print("\nPaired Wilcoxon signed-rank test:")
print("The before and after values are paired for the same 30 observations.")
print(f"W = {w_stat:.1f}, p = {p_w:.4f}")
print("Parametric alternative: paired t-test.")

paired = pd.DataFrame({"before": before, "after": after})
figure, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].boxplot([group_a, group_b])
axes[0].set_xticks([1, 2], ["Group A", "Group B"])
axes[0].set(title="Independent Samples", ylabel="Value")
axes[1].plot([paired["before"], paired["after"]], color="gray", alpha=0.35)
axes[1].scatter([0]*30, paired["before"], label="Before")
axes[1].scatter([1]*30, paired["after"], label="After")
axes[1].set(title="Paired Observations", xticks=[0, 1],
            xticklabels=["Before", "After"])
axes[1].legend()
figure.tight_layout()
print("Saved:", save_figure("19_nonparametric.png", figure))

print("\nInterpretation:")
print("Non-parametric tests are useful for skewed or ordinal data and do not "
      "require normal population distributions. Paired Wilcoxon rows must be "
      "matched; this implementation creates actual before/after pairs.")
