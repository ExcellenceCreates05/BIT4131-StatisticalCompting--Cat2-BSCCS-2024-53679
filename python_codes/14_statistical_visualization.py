"""Topic 14: Statistical data visualization."""

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_iris

from project_utils import save_figure


iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df["species"] = [iris.target_names[i] for i in iris.target]

figure, axes = plt.subplots(2, 3, figsize=(15, 9))
sns.histplot(data=df, x="sepal length (cm)", hue="species", ax=axes[0, 0])
axes[0, 0].set(title="Histogram: Sepal Length",
               xlabel="Sepal length (cm)", ylabel="Frequency")
sns.boxplot(data=df, x="species", y="petal length (cm)", ax=axes[0, 1])
axes[0, 1].set(title="Boxplot: Petal Length",
               xlabel="Species", ylabel="Petal length (cm)")
sns.scatterplot(data=df, x="sepal length (cm)",
                y="petal length (cm)", hue="species", ax=axes[0, 2])
axes[0, 2].set(title="Scatter: Length Relationship",
               xlabel="Sepal length (cm)", ylabel="Petal length (cm)")
sns.kdeplot(data=df, x="sepal width (cm)", hue="species", fill=True,
            ax=axes[1, 0])
axes[1, 0].set(title="Density: Sepal Width",
               xlabel="Sepal width (cm)", ylabel="Density")

grouped = df.groupby("species")["petal length (cm)"].mean()
axes[1, 1].plot(grouped.index, grouped.values, marker="o")
axes[1, 1].set(title="Line Graph: Mean Petal Length",
               xlabel="Species", ylabel="Mean petal length (cm)")

axes[1, 2].axis("off")
axes[1, 2].text(
    0.02, 0.88,
    "When to use each plot:\n"
    "- Histogram: distribution\n"
    "- Boxplot: median, IQR, outliers\n"
    "- Scatter: relationships\n"
    "- Density: smooth shape\n"
    "- Line: ordered comparisons",
    va="top",
)
axes[1, 2].set_title("Purpose of Statistical Plots")
figure.tight_layout()
print("Saved:", save_figure("14_statistical_visualizations.png", figure))
print("\nInterpretation:")
print("The plots show species differences, distribution shape, outliers, and "
      "the positive relationship between sepal and petal dimensions.")
