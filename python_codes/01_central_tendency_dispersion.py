"""Topic 1: Measures of central tendency and dispersion."""

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from data_setup import create_datasets
from project_utils import RAW_DATA_DIR, save_figure, save_table


create_datasets()
df = pd.read_csv(RAW_DATA_DIR / "exam_scores.csv")
values = df["exam_score"]

q1 = values.quantile(0.25)
q3 = values.quantile(0.75)
summary = pd.DataFrame({
    "value": [
        values.mean(), values.median(), values.mode().iloc[0],
        values.var(), values.std(), values.max() - values.min(),
        q1, q3, q3 - q1,
    ]
}, index=["Mean", "Median", "Mode", "Variance", "Standard deviation",
          "Range", "Q1", "Q3", "IQR"])

print("=== Mean, median and dispersion ===")
print(summary.round(3).to_string())
save_table(summary.round(3), "01_descriptive_statistics.csv")

figure, axes = plt.subplots(1, 2, figsize=(10, 4))
sns.histplot(values, kde=True, ax=axes[0])
axes[0].set(title="Distribution of Synthetic Exam Scores",
            xlabel="Exam score", ylabel="Frequency")
sns.boxplot(y=values, ax=axes[1])
axes[1].set(title="Boxplot of Synthetic Exam Scores", ylabel="Exam score")
figure.tight_layout()
print("Saved:", save_figure("01_central_tendency_dispersion.png", figure))

mean, median = values.mean(), values.median()
print("\nInterpretation:")
print(f"The mean ({mean:.2f}) and median ({median:.2f}) are close, suggesting "
      "limited skew. The IQR is "
      f"{q3 - q1:.2f}, while the standard deviation is {values.std():.2f}. "
      "The boxplot communicates the middle 50% and any extreme observations.")
