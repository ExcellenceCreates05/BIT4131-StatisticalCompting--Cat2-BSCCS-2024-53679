"""Topic 16: One-way ANOVA and Tukey HSD."""

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
from statsmodels.formula.api import ols
from statsmodels.stats.multicomp import pairwise_tukeyhsd

from data_setup import create_datasets
from project_utils import RAW_DATA_DIR, save_figure, save_table


create_datasets()
df = pd.read_csv(RAW_DATA_DIR / "anova_groups.csv")
means = df.groupby("group")["score"].mean()

print("H0: all three population group means are equal")
print("H1: at least one population group mean differs")
print("Significance level: alpha = 0.05")
print("\nGroup means:")
print(means.round(3).to_string())

model = ols("score ~ C(group)", data=df).fit()
anova_table = sm.stats.anova_lm(model, typ=2)
print("\nANOVA table:")
print(anova_table.round(5).to_string())
save_table(anova_table.round(5), "16_anova_table.csv")

tukey = pairwise_tukeyhsd(df["score"], df["group"], alpha=0.05)
print("\nTukey HSD:")
print(tukey.summary())

figure, ax = plt.subplots(figsize=(8, 5))
sns.boxplot(data=df, x="group", y="score", ax=ax)
sns.stripplot(data=df, x="group", y="score", color="black", alpha=0.35, ax=ax)
ax.set(title="One-Way ANOVA: Group Comparison",
       xlabel="Experimental group", ylabel="Score")
print("Saved:", save_figure("16_anova_group_comparison.png", figure))

row = anova_table.iloc[0]
print("\nInterpretation:")
print(
    f"F({int(row['df'])},{int(anova_table.iloc[1]['df'])})="
    f"{row['F']:.3f}, p={row['PR(>F)']:.4g}. "
    + ("Reject H0." if row["PR(>F)"] < 0.05 else "Fail to reject H0.")
    + " Tukey HSD identifies which specific group means differ."
)
