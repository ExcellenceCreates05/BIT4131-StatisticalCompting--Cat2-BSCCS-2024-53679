"""Topic 8: Simple linear regression and least squares."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

from data_setup import create_datasets
from project_utils import RAW_DATA_DIR, save_figure, save_table


create_datasets()
df = pd.read_csv(RAW_DATA_DIR / "linear_regression.csv")
x = df["study_hours"]
y = df["exam_score"]
design = sm.add_constant(x)
model = sm.OLS(y, design).fit()

print(model.summary())
print("Regression equation:")
print(f"exam_score = {model.params['const']:.3f} "
      f"+ {model.params['study_hours']:.3f} * study_hours")

residuals = pd.DataFrame({
    "fitted": model.fittedvalues,
    "residual": model.resid,
    "standardized_residual": model.get_influence().resid_studentized_internal,
})
save_table(residuals, "08_residuals.csv")

figure, axes = plt.subplots(1, 3, figsize=(13, 4))
axes[0].scatter(x, y, alpha=0.65)
axes[0].plot(x, model.fittedvalues, color="red")
axes[0].set(title="Fitted Regression", xlabel="Study hours", ylabel="Exam score")
axes[1].scatter(model.fittedvalues, model.resid, alpha=0.65)
axes[1].axhline(0, color="red", linestyle="--")
axes[1].set(title="Residuals vs Fitted", xlabel="Fitted value", ylabel="Residual")
sm.graphics.qqplot(model.resid, line="45", ax=axes[2])
axes[2].set(title="Residual Q-Q Plot")
figure.tight_layout()
print("Saved:", save_figure("08_linear_regression_diagnostics.png", figure))
print("\nInterpretation:")
print(f"R-squared is {model.rsquared:.3f}; the slope is "
      f"{model.params['study_hours']:.3f} and its p-value is "
      f"{model.pvalues['study_hours']:.4g}. Residual plots are used to inspect "
      "linearity, variance, and normality assumptions.")
