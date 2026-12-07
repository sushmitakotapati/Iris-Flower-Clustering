import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# Load dataset
df = pd.read_csv("Iris.csv")

# Select numerical features
X = df[[
    "SepalLengthCm",
    "SepalWidthCm",
    "PetalLengthCm",
    "PetalWidthCm"
]]

# Scale the data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Apply K-Means clustering
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df["Cluster"] = kmeans.fit_predict(X_scaled)

# Display cluster centers
print("K-Means Clustering Completed!")
print("\nCluster Centers:")
print(kmeans.cluster_centers_)

# Display cluster counts
print("\nNumber of flowers in each cluster:")
print(df["Cluster"].value_counts().sort_index())

# Compare clusters with actual species
print("\nComparison of Clusters and Actual Species:")
print(pd.crosstab(df["Species"], df["Cluster"]))

import matplotlib.pyplot as plt

# Visualize clusters using first two features
plt.figure(figsize=(8, 6))

plt.scatter(
    X_scaled[:, 0],
    X_scaled[:, 1],
    c=df["Cluster"],
    cmap="viridis",
    s=50
)

plt.xlabel("Sepal Length (Scaled)")
plt.ylabel("Sepal Width (Scaled)")
plt.title("Iris Flower Clustering using K-Means")
plt.colorbar(label="Cluster")

plt.savefig("iris_clusters.png")
plt.show()

from sklearn.decomposition import PCA

# Apply PCA to reduce 4 dimensions to 2
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# Display PCA results
print("\nPCA Results:")
print("Reduced dataset shape:", X_pca.shape)

print("\nExplained Variance Ratio:")
print(pca.explained_variance_ratio_)

print("\nTotal Explained Variance:")
print(sum(pca.explained_variance_ratio_))

# Visualize PCA results
plt.figure(figsize=(8, 6))
plt.scatter(
    X_pca[:, 0],
    X_pca[:, 1],
    c=df["Cluster"],
    cmap="viridis",
    s=50
)

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("Iris Clustering using PCA")
plt.colorbar(label="Cluster")

plt.savefig("iris_pca.png")
plt.show()