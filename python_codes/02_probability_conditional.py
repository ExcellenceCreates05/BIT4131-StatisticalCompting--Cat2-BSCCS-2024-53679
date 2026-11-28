"""Topic 2: Probability and conditional probability."""

import numpy as np
import pandas as pd


rng = np.random.default_rng(2024)
n = 100_000
disease = rng.random(n) < 0.01
positive = np.where(
    disease,
    rng.random(n) < 0.95,
    rng.random(n) < 0.10,
)

counts = pd.crosstab(
    pd.Series(disease, name="Disease"),
    pd.Series(positive, name="Test positive"),
)
joint = (disease & positive).mean()
marginal_disease = disease.mean()
marginal_positive = positive.mean()
conditional = joint / marginal_positive

prior = 0.01
sensitivity = 0.95
specificity = 0.90
bayes = (sensitivity * prior) / (
    sensitivity * prior + (1 - specificity) * (1 - prior)
)

print("Contingency table (counts):")
print(counts)
print("\nJoint P(Disease and Positive) =", f"{joint:.5f}")
print("Marginal P(Disease)          =", f"{marginal_disease:.5f}")
print("Marginal P(Positive)         =", f"{marginal_positive:.5f}")
print("P(Disease | Positive)        =", f"{conditional:.5f}")
print("Worked Bayes result          =", f"{bayes:.5f}")
print(
    "\nInterpretation: A positive result is not highly diagnostic here because "
    f"base prevalence is only {prior:.1%}; the posterior probability is "
    f"{bayes:.1%}. This is the base-rate effect."
)
