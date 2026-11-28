"""Topic 10: Eigenvalues, eigenvectors, and PCA."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

from project_utils import save_figure, save_table


iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
scaled = StandardScaler().fit_transform(df)
covariance = np.cov(scaled, rowvar=False)
eigenvalues, eigenvectors = np.linalg.eigh(covariance)
order = np.argsort(eigenvalues)[::-1]
eigenvalues = eigenvalues[order]
eigenvectors = eigenvectors[:, order]

pca = PCA()
scores = pca.fit_transform(scaled)
loadings = pca.components_.T * np.sqrt(pca.explained_variance_)

print("Covariance matrix (standardized variables):")
print(pd.DataFrame(covariance, index=df.columns, columns=df.columns).round(3))
print("\nEigenvalues:", np.round(eigenvalues, 3))
print("Eigenvectors:\n", np.round(eigenvectors, 3))
print("Explained variance ratios:", np.round(pca.explained_variance_ratio_, 3))
print("Cumulative explained variance:",
      np.round(np.cumsum(pca.explained_variance_ratio_), 3))

loading_table = pd.DataFrame(
    loadings,
    index=df.columns,
    columns=[f"PC{i+1}" for i in range(loadings.shape[1])],
)
print("\nComponent loadings:")
print(loading_table.round(3).to_string())
save_table(loading_table.round(3), "10_pca_loadings.csv")

figure, axes = plt.subplots(1, 2, figsize=(11, 4))
components = np.arange(1, len(pca.explained_variance_) + 1)
axes[0].plot(components, pca.explained_variance_, "o-", label="Eigenvalue")
axes[0].set(title="Scree Plot", xlabel="Principal component",
            ylabel="Explained variance")
axes[0].legend()
axes[1].scatter(scores[:, 0], scores[:, 1], c=iris.target,
                cmap="viridis", alpha=0.75)
axes[1].set(title="PCA Score Plot", xlabel="PC1", ylabel="PC2")
figure.tight_layout()
print("Saved:", save_figure("10_pca.png", figure))
print("\nInterpretation:")
print("Standardization is used because the Iris variables have different units.")
print("The first two components preserve "
      f"{pca.explained_variance_ratio_[:2].sum():.1%} of standardized variance.")
