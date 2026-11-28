"""Topic 18: Logistic regression with held-out evaluation."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

from project_utils import save_figure


X, y = make_classification(
    n_samples=300,
    n_features=2,
    n_informative=2,
    n_redundant=0,
    random_state=2024,
)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=2024, stratify=y
)

model = LogisticRegression(random_state=2024)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]

print("Logistic function: p(y=1|x) = 1 / (1 + exp(-(b0+b1*x1+b2*x2)))")
print("Intercept:", np.round(model.intercept_, 4))
print("Coefficients:", np.round(model.coef_[0], 4))
print("Odds ratios:",
      pd.Series(np.exp(model.coef_[0]), index=["x1", "x2"]).round(4).to_string())
print("\nFirst ten test predicted probabilities:",
      np.round(probabilities[:10], 3))

matrix = confusion_matrix(y_test, y_pred)
print("\nHeld-out confusion matrix:")
print(pd.DataFrame(matrix,
                   index=["Actual 0", "Actual 1"],
                   columns=["Predicted 0", "Predicted 1"]))
print("\nHeld-out classification report:")
print(classification_report(y_test, y_pred))
print(f"Accuracy  : {accuracy_score(y_test, y_pred):.3f}")
print(f"Precision : {precision_score(y_test, y_pred):.3f}")
print(f"Recall    : {recall_score(y_test, y_pred):.3f}")
print(f"F1-score  : {f1_score(y_test, y_pred):.3f}")

figure, axes = plt.subplots(1, 2, figsize=(10, 4))
ConfusionMatrixDisplay(matrix, display_labels=model.classes_).plot(ax=axes[0])
axes[0].set_title("Held-Out Confusion Matrix")
axes[1].scatter(X_test[:, 0], X_test[:, 1], c=y_pred,
                cmap="coolwarm", alpha=0.75)
axes[1].set(title="Held-Out Predicted Classes",
            xlabel="Feature 1", ylabel="Feature 2")
figure.tight_layout()
print("Saved:", save_figure("18_logistic_regression.png", figure))
print("\nInterpretation:")
print("The model is evaluated on 30% held-out data, not on training rows. "
      "The odds ratio exp(beta) is multiplicative change in odds for a one-unit "
      "increase in a predictor.")
