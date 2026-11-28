"""Topic 7: Covariance and correlation."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from project_utils import save_figure, save_table


rng = np.random.default_rng(2024)
x = rng.normal(0, 1, 100)
y = 0.7 * x + rng.normal(0, 0.7, 100)
df = pd.DataFrame({"Study hours": x, "Exam score": y})

covariance = df.cov()
correlation = df.corr()
pearson_r = df["Study hours"].corr(df["Exam score"])

print("Covariance matrix:")
print(covariance.round(3))
save_table(covariance.round(3), "07_covariance_matrix.csv")
print("\nCorrelation matrix:")
print(correlation.round(3))
save_table(correlation.round(3), "07_correlation_matrix.csv")
print(f"\nPearson r = {pearson_r:.3f}")

figure, axes = plt.subplots(1, 2, figsize=(11, 4))
sns.scatterplot(data=df, x="Study hours", y="Exam score", ax=axes[0])
sns.heatmap(correlation, annot=True, cmap="coolwarm", vmin=-1, vmax=1,
            ax=axes[1])
axes[0].set(title="Scatter Plot")
axes[1].set(title="Correlation Matrix")
figure.tight_layout()
print("Saved:", save_figure("07_correlation_covariance.png", figure))
print("\nInterpretation:")
print(f"The variables have a positive correlation of {pearson_r:.3f}, "
      "indicating a strong positive association. Correlation does not establish causation.")
