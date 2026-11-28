"""Topic 21: Multivariate analysis with scaled K-means clustering."""

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from data_setup import create_datasets
from project_utils import RAW_DATA_DIR, save_dataset, save_figure, save_table


create_datasets()
df = pd.read_csv(RAW_DATA_DIR / "multivariate.csv")
print("Descriptive summary:")
print(df.describe().round(2).to_string())
print("\nCovariance matrix:")
print(df.cov().round(2).to_string())
print("\nCorrelation structure:")
print(df.corr().round(3).to_string())
save_table(df.corr().round(3), "21_correlation_structure.csv")

scaler = StandardScaler()
scaled = scaler.fit_transform(df)
kmeans = KMeans(n_clusters=3, random_state=2024, n_init=10)
labels = kmeans.fit_predict(scaled)
df["cluster"] = labels
centroids = pd.DataFrame(
    scaler.inverse_transform(kmeans.cluster_centers_),
    columns=df.columns[:3],
)

print("\nCluster sizes:")
print(df["cluster"].value_counts().sort_index().to_string())
print("\nCluster centroids (original units):")
print(centroids.round(2).to_string())
save_table(df, "21_cluster_assignments.csv")
save_dataset(df, "21_cluster_assignments.csv", processed=True)

figure, ax = plt.subplots(figsize=(8, 5))
ax.scatter(df["annual_income"], df["purchase_frequency"],
           c=labels, cmap="viridis", alpha=0.7)
ax.scatter(centroids["annual_income"], centroids["purchase_frequency"],
           c="red", s=180, marker="X", label="Centroids")
ax.set(title="K-Means Clusters",
       xlabel="Annual income", ylabel="Purchase frequency")
ax.legend()
figure.tight_layout()
print("Saved:", save_figure("21_multivariate_kmeans.png", figure))
print("\nInterpretation:")
print("Variables are standardized before K-means because income, frequency, "
      "and satisfaction have different scales. Cluster labels and centroids "
      "summarize distinct customer patterns.")
