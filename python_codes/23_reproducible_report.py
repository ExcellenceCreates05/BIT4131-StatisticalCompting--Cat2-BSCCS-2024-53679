"""Topic 23: Reproducible integrated statistical reporting."""

import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

from data_setup import create_datasets
from project_utils import RAW_DATA_DIR, save_figure, save_table


create_datasets()
scores = pd.read_csv(RAW_DATA_DIR / "exam_scores.csv")["exam_score"]

print("=" * 70)
print("INTEGRATED BIT 4131 STATISTICAL COMPUTING REPORT")
print("=" * 70)
print("\n1. Dataset description")
print("Reusable synthetic exam-score dataset: 200 observations.")
print("Source: project data_setup.py, seed 2024.")
print("\n2. Research question")
print("How are exam scores distributed, and what can be estimated about the "
      "population mean?")
print("\n3. Methodology")
print("Descriptive analysis, histogram/boxplot visualization, and a 95% "
      "Student t confidence interval.")

mean = scores.mean()
std = scores.std(ddof=1)
n = len(scores)
ci = stats.t.interval(
    0.95,
    df=n - 1,
    loc=mean,
    scale=stats.sem(scores),
)
summary = pd.DataFrame({
    "Statistic": ["n", "Mean", "Median", "SD", "Q1", "Q3",
                  "Lower 95% CI", "Upper 95% CI"],
    "Value": [n, mean, scores.median(), std,
              scores.quantile(0.25), scores.quantile(0.75),
              ci[0], ci[1]],
})
print("\n4. Numerical outputs")
print(summary.round(3).to_string(index=False))
save_table(summary.set_index("Statistic"), "23_reproducible_report.csv")

figure, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].hist(scores, bins=20, edgecolor="black", alpha=0.75)
axes[0].axvline(mean, color="red", linestyle="--", label=f"Mean={mean:.2f}")
axes[0].set(title="Exam Score Distribution",
            xlabel="Exam score", ylabel="Frequency")
axes[0].legend()
axes[1].errorbar([mean], [0], xerr=[[mean-ci[0]], [ci[1]-mean]],
                 fmt="o", capsize=8)
axes[1].axvline(mean, color="red", linestyle="--")
axes[1].set(title="95% Confidence Interval",
            xlabel="Population mean estimate", yticks=[],
            ylim=(-0.5, 0.5))
figure.tight_layout()
print("Saved:", save_figure("23_reproducible_report.png", figure))

print("\n5. Interpretation")
print(f"The mean score is {mean:.2f} with sample SD {std:.2f}. The 95% "
      f"t interval is ({ci[0]:.2f}, {ci[1]:.2f}).")
print("\n6. Conclusion")
print("The synthetic score distribution is summarized reproducibly and the "
      "interval quantifies uncertainty about the population mean.")
print("\n7. Reproducibility")
print("Seed: 2024; environment: requirements.txt/environment.yml; "
      "generated datasets: data/raw; figures: data/figures.")
