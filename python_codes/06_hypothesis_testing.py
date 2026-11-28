"""Topic 6: One-sample hypothesis test."""

import numpy as np
from scipy import stats


rng = np.random.default_rng(2024)
sample = rng.normal(103, 10, 30)
null_mean = 100
alpha = 0.05

t_stat, p_value = stats.ttest_1samp(sample, null_mean)
df = len(sample) - 1

print("H0: population mean = 100")
print("H1: population mean != 100")
print(f"Significance level alpha = {alpha}")
print(f"Sample mean = {sample.mean():.3f}")
print(f"t statistic = {t_stat:.3f}")
print(f"Degrees of freedom = {df}")
print(f"p-value = {p_value:.4f}")
print("Decision rule: reject H0 when p-value < alpha.")
decision = "Reject H0" if p_value < alpha else "Fail to reject H0"
print("Decision:", decision)
print(
    "\nInterpretation:",
    "The sample provides statistically detectable evidence of a mean different "
    "from 100." if p_value < alpha else
    "The sample does not provide statistically detectable evidence that the "
    "mean differs from 100."
)
