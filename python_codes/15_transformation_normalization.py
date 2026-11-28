"""Topic 15: Data transformation and normalization."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from project_utils import save_dataset, save_figure, save_table


rng = np.random.default_rng(2024)
raw = pd.DataFrame({"value": rng.exponential(scale=3, size=500)})
standardized = pd.DataFrame(
    StandardScaler().fit_transform(raw),
    columns=["z_score"],
)
normalized = pd.DataFrame(
    MinMaxScaler().fit_transform(raw),
    columns=["min_max"],
)
comparison = pd.concat([raw, standardized, normalized], axis=1)

print("Numerical summaries:")
print(comparison.describe().round(3).to_string())
save_table(comparison.describe().round(3), "15_transformation_summary.csv")
save_table(comparison, "15_transformed_data.csv")
save_dataset(comparison, "15_transformed_data.csv", processed=True)

figure, axes = plt.subplots(1, 3, figsize=(12, 4))
for ax, column, title in zip(
    axes,
    ["value", "z_score", "min_max"],
    ["Original", "Z-score", "Min-max"],
):
    ax.hist(comparison[column], bins=30)
    ax.set(title=title, xlabel=column, ylabel="Frequency")
figure.tight_layout()
print("Saved:", save_figure("15_transformation_normalization.png", figure))
print("\nInterpretation:")
print("Standardization gives mean 0 and standard deviation 1. Min-max scaling "
      "puts values in [0,1]. Neither transformation changes relative order.")
