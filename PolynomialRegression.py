# Polynomial Regression on California Housing Dataset

# Step 1: Import required libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Step 2: Load dataset
housing = fetch_california_housing()

# Step 3: Create DataFrame
df = pd.DataFrame(
    housing.data,
    columns=housing.feature_names
)

# Step 4: Target Variable
df['HouseValue'] = housing.target

# Step 5: Independent and dependent variables
X = df[['MedInc']]
y = df['HouseValue']

# Step 6: Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Step 7: Polynomial Feature Transformation
poly = PolynomialFeatures(degree=2)

X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)

# Step 8: Model Training
model = LinearRegression()

model.fit(X_train_poly, y_train)

# Step 9: Prediction
y_pred = model.predict(X_test_poly)

# Step 10: Performance Evaluation
mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)

print("Mean Squared Error :", mse)
print("Root Mean Squared Error :", rmse)
print("R2 Score :", r2)

# Step 11: Visualization
plt.figure(figsize=(8, 5))

plt.scatter(
    X_test,
    y_test,
    color='blue',
    alpha=0.5,
    label='Actual Values'
)

# Sort values for smooth regression curve
sorted_indices = np.argsort(
    X_test.values.flatten()
)

plt.plot(
    X_test.values.flatten()[sorted_indices],
    y_pred[sorted_indices],
    color='red',
    linewidth=2,
    label='Polynomial Regression Curve'
)

plt.xlabel("Median Income")
plt.ylabel("Median House Value")

plt.title(
    "Polynomial Regression on California Housing Dataset"
)

plt.legend()
plt.show()
