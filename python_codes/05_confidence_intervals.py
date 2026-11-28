"""Topic 5: Confidence interval for a population mean."""

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from project_utils import save_figure


rng = np.random.default_rng(2024)
data = rng.normal(loc=50, scale=8, size=40)
n = len(data)
mean = data.mean()
se = stats.sem(data)
df = n - 1
t_critical = stats.t.ppf(0.975, df)
lower = mean - t_critical * se
upper = mean + t_critical * se

print(f"Sample mean = {mean:.3f}")
print(f"Sample SD = {data.std(ddof=1):.3f}")
print(f"n = {n}, df = {df}, SE = {se:.3f}")
print(f"t critical (0.975, df={df}) = {t_critical:.3f}")
print(f"Formula: {mean:.3f} +/- {t_critical:.3f} * {se:.3f}")
print(f"95% t confidence interval = ({lower:.3f}, {upper:.3f})")

figure, ax = plt.subplots(figsize=(8, 3))
ax.errorbar([mean], [0], xerr=[[mean-lower], [upper-mean]],
            fmt="o", capsize=8, color="navy")
ax.axvline(50, color="gray", linestyle="--", label="Hypothesized mean")
ax.set(title="95% Confidence Interval for the Mean",
       xlabel="Exam-like measurement", yticklabels=[], ylim=(-0.5, 0.5))
ax.legend()
print("Saved:", save_figure("05_confidence_interval.png", figure))
print("\nInterpretation:")
print("We are 95% confident by the interval procedure that the population mean "
      "lies in the displayed interval; this is not a probability for one fixed mean.")
