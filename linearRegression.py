
# Linear Regression using Diabetes Dataset

import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    root_mean_squared_error,
    r2_score,
    explained_variance_score,
    max_error
)

# 1. Load dataset
data = load_diabetes()

X = data.data
y = data.target

# 2. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Create model
model = LinearRegression()

# 4. Train model
model.fit(X_train, y_train)

# 5. Predict values
y_pred = model.predict(X_test)

# 6. Evaluation metrics
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

n = len(y_test)
p = X_test.shape[1]

adjusted_r2 = 1 - ((1 - r2) * (n - 1) / (n - p - 1))

evs = explained_variance_score(y_test, y_pred)
max_err = max_error(y_test, y_pred)

# 7. Display evaluation results
print("\n--- Model Evaluation ---")

print("Mean Absolute Error (MAE):", mae)
print("Mean Squared Error (MSE):", mse)
print("Root Mean Squared Error (RMSE):", rmse)
print("R2 Score:", r2)
print("Adjusted R2 Score:", adjusted_r2)
print("Explained Variance Score:", evs)
print("Maximum Error:", max_err)

# 8. Actual vs Predicted values
print("\n--- Actual vs Predicted ---")

for actual, predicted in zip(y_test[:10], y_pred[:10]):
    print(f"Actual: {actual:.2f}, Predicted: {predicted:.2f}")

# 9. Visualization
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Values")
plt.ylabel("Predicted Values")
plt.title("Linear Regression - Actual vs Predicted")
plt.show()
