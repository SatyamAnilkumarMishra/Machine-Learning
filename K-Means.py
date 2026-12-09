# K-Means Clustering on Iris Dataset

# Step 1: Import required libraries
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

# Step 2: Load the dataset
iris = load_iris()

X = iris.data

features = pd.DataFrame(
    X,
    columns=iris.feature_names
)

print("First five records:")
print(features.head())

# Step 3: Apply K-Means clustering
kmeans = KMeans(
    n_clusters=3,
    random_state=42
)

kmeans.fit(X)

# Get cluster labels
labels = kmeans.labels_

# Step 4: Visualize the clusters using first two features
plt.scatter(
    X[:, 0],
    X[:, 1],
    c=labels,
    cmap='viridis'
)

plt.xlabel('Sepal Length')
plt.ylabel('Sepal Width')

plt.title('K-Means Clustering (k=3)')

plt.grid(True)

plt.show()

# Step 5: Print inertia (Sum of Squared Distances)
print(
    "Inertia (Within-Cluster Sum of Squares):",
    kmeans.inertia_
)

# Step 6: Print cluster centroids
print("\nCluster Centroids:")
print(kmeans.cluster_centers_)
