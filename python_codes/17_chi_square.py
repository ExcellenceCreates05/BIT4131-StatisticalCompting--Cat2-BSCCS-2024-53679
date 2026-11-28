"""Topic 17: Chi-square test of independence."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import chi2_contingency

from project_utils import save_figure, save_table


observed = pd.DataFrame(
    [[40, 10], [30, 20]],
    index=["Treatment", "Control"],
    columns=["Recovered", "Not recovered"],
)
chi2, p, dof, expected_array = chi2_contingency(observed.values)
expected = pd.DataFrame(
    expected_array,
    index=observed.index,
    columns=observed.columns,
)

print("Observed frequencies:")
print(observed)
save_table(observed, "17_observed_contingency.csv")
print("\nExpected frequencies:")
print(expected.round(2))
save_table(expected.round(2), "17_expected_contingency.csv")
print(f"\nChi-square statistic: {chi2:.3f}")
print(f"Degrees of freedom: {dof}")
print(f"p-value: {p:.4f}")
print("H0: treatment and recovery are independent.")
print("H1: treatment and recovery are associated.")

figure, axes = plt.subplots(1, 2, figsize=(10, 4))
sns.heatmap(observed, annot=True, fmt="d", cmap="Blues", ax=axes[0])
axes[0].set_title("Observed Frequencies")
sns.heatmap(expected, annot=True, fmt=".1f", cmap="Purples", ax=axes[1])
axes[1].set_title("Expected Frequencies")
figure.tight_layout()
print("Saved:", save_figure("17_chi_square_contingency.png", figure))
print("\nAssumptions:")
print("Observations are independent and expected counts should generally be at "
      "least 5. Here all expected counts exceed 5.")
print("\nConclusion:",
      "Reject independence." if p < 0.05 else "No evidence against independence.")
