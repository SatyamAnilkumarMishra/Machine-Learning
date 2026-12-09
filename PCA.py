# Principal Component Analysis (PCA) on Smartphone Dataset

# Step 1: Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Step 2: Set plotting style
sns.set(style="whitegrid")

# Step 3: Load Dataset
df = pd.read_csv("smartphone_cleaned_data.csv")

print("Dataset Shape:", df.shape)

# Step 4: Select Numerical Features
numeric_df = df.select_dtypes(include=np.number).copy()

# Step 5: Handle Missing Values
for column in numeric_df.columns:
    numeric_df[column] = numeric_df[column].fillna(
        numeric_df[column].median()
    )

# Step 6: Standardize Data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(numeric_df)

print("\nShape of Standardized Data:")
print(X_scaled.shape)

# Step 7: Apply PCA
pca = PCA()
X_pca = pca.fit_transform(X_scaled)

print("\nOriginal Shape:", X_scaled.shape)
print("PCA Shape:", X_pca.shape)

# Step 8: Explained Variance Ratio
print("\nExplained Variance Ratio:")

for i, variance in enumerate(
    pca.explained_variance_ratio_,
    start=1
):
    print(f"PC{i}: {variance * 100:.2f}%")

# Step 9: Cumulative Explained Variance
cumulative_variance = np.cumsum(
    pca.explained_variance_ratio_
)

print("\nCumulative Explained Variance:")

for i, variance in enumerate(
    cumulative_variance,
    start=1
):
    print(f"PC1 to PC{i}: {variance * 100:.2f}%")

# Step 10: Reduce Data to Two Principal Components
pca_2 = PCA(n_components=2)

X_pca_2 = pca_2.fit_transform(X_scaled)

print("\nTotal Variance Explained by First Two Components:")

print(
    np.sum(
        pca_2.explained_variance_ratio_
    ) * 100
)

# Step 11: Create DataFrame of Principal Components
pca_df = pd.DataFrame(
    X_pca_2,
    columns=["PC1", "PC2"]
)

print("\nFirst Five Records:")
print(pca_df.head())

# Step 12: Visualize PCA Components
plt.figure(figsize=(8, 6))

plt.scatter(
    pca_df["PC1"],
    pca_df["PC2"],
    alpha=0.7
)

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")

plt.title("PCA on Smartphone Dataset")

plt.grid(True)

plt.show()
