"""Topic 22: Missing-data analysis and mean imputation."""

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.impute import SimpleImputer

from data_setup import create_datasets
from project_utils import RAW_DATA_DIR, save_dataset, save_figure, save_table


create_datasets()
df_missing = pd.read_csv(RAW_DATA_DIR / "missing_data.csv")

missing_counts = df_missing.isna().sum()
missing_percent = df_missing.isna().mean().mul(100).round(1)
missing_summary = pd.DataFrame({
    "missing_count": missing_counts,
    "missing_percent": missing_percent,
})
print("Missing-value summary:")
print(missing_summary)
save_table(missing_summary, "22_missing_summary.csv")

imputer = SimpleImputer(strategy="mean")
df_imputed = pd.DataFrame(
    imputer.fit_transform(df_missing),
    columns=df_missing.columns,
)
save_table(df_imputed, "22_imputed_data.csv")
save_dataset(df_imputed, "22_imputed_data.csv", processed=True)

print("\nMeans before imputation:")
print(df_missing.mean().round(3).to_string())
print("\nMeans after mean imputation:")
print(df_imputed.mean().round(3).to_string())

figure, axes = plt.subplots(1, 2, figsize=(11, 4))
missing_summary["missing_count"].plot.bar(ax=axes[0])
axes[0].set(title="Missing-Value Counts",
            xlabel="Variable", ylabel="Missing observations")
df_missing.plot(kind="density", ax=axes[1])
df_imputed.add_suffix(" (imputed)").plot(
    kind="density", ax=axes[1], linestyle="--"
)
axes[1].set(title="Before/After Distributions", xlabel="Value")
axes[1].legend(fontsize=7)
figure.tight_layout()
print("Saved:", save_figure("22_missing_data.png", figure))

print("\nMissingness mechanisms:")
print("- MCAR: missingness is unrelated to observed and unobserved values.")
print("- MAR: missingness depends on observed variables.")
print("- MNAR: missingness depends on the unobserved value itself.")
print("\nImputation limitations:")
print("Mean imputation preserves means but understates variability and "
      "can distort correlations. Multiple imputation is preferred for "
      "uncertainty-aware analysis.")
