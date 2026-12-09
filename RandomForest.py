# Random Forest Classification on Nonlinear Moons Dataset

# Step 1: Import libraries
from sklearn.datasets import make_moons
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
import numpy as np

# Step 2: Generate nonlinear data
X, y = make_moons(
    n_samples=300,
    noise=0.25,
    random_state=42
)

# Step 3: Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42
)

# Step 4: Train the Random Forest model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# Step 5: Predict and evaluate
y_pred = model.predict(X_test)

print("Test Accuracy:", accuracy_score(y_test, y_pred))

# Step 6: Plot decision boundary
h = 0.02

x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1

xx, yy = np.meshgrid(
    np.arange(x_min, x_max, h),
    np.arange(y_min, y_max, h)
)

# Predict classes for all grid points
Z = model.predict(
    np.c_[xx.ravel(), yy.ravel()]
)

Z = Z.reshape(xx.shape)

# Visualize decision boundary
plt.contourf(
    xx,
    yy,
    Z,
    alpha=0.4,
    cmap='coolwarm'
)

# Plot original data points
plt.scatter(
    X[:, 0],
    X[:, 1],
    c=y,
    edgecolors='k',
    cmap='coolwarm'
)

plt.title("Random Forest - Moons Data")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")

plt.grid(True)

plt.show()
