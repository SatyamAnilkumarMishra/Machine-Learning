
# Step 1: Import necessary libraries
from sklearn.datasets import load_iris
from sklearn.linear_model import Perceptron
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
import numpy as np

# Step 2: Load dataset and filter for binary classification
# (Setosa vs Versicolor)
iris = load_iris()

X = iris.data[:, [0, 2]]  # Sepal length and petal length
y = iris.target

# Remove class 2 (Virginica)
X = X[y != 2]
y = y[y != 2]

# Step 3: Train-test split and feature scaling
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=1,
    stratify=y
)

sc = StandardScaler()

X_train_std = sc.fit_transform(X_train)
X_test_std = sc.transform(X_test)

# Step 4: Train Perceptron model
ppn = Perceptron(
    max_iter=40,
    eta0=0.1,
    random_state=1
)

ppn.fit(X_train_std, y_train)

# Step 5: Predict and evaluate
y_pred = ppn.predict(X_test_std)

print("Actual values:    ", y_test)
print("Predicted values: ", y_pred)

print(f"Accuracy: {accuracy_score(y_test, y_pred):.2f}")

# Step 6: Visualize decision boundary (Training Data)
x_min = X_train_std[:, 0].min() - 1
x_max = X_train_std[:, 0].max() + 1

y_min = X_train_std[:, 1].min() - 1
y_max = X_train_std[:, 1].max() + 1

xx, yy = np.meshgrid(
    np.arange(x_min, x_max, 0.01),
    np.arange(y_min, y_max, 0.01)
)

Z = ppn.predict(
    np.array([xx.ravel(), yy.ravel()]).T
)

Z = Z.reshape(xx.shape)

plt.contourf(xx, yy, Z, alpha=0.3)

plt.scatter(
    X_train_std[:, 0],
    X_train_std[:, 1],
    c=y_train,
    marker='o',
    edgecolor='k'
)

plt.title('Perceptron Decision Boundary (Training Data)')
plt.xlabel('Sepal length (standardized)')
plt.ylabel('Petal length (standardized)')
plt.show()

# Step 7: Visualize decision boundary (Testing Data)
x_min = X_test_std[:, 0].min() - 1
x_max = X_test_std[:, 0].max() + 1

y_min = X_test_std[:, 1].min() - 1
y_max = X_test_std[:, 1].max() + 1

xx, yy = np.meshgrid(
    np.arange(x_min, x_max, 0.01),
    np.arange(y_min, y_max, 0.01)
)

Z = ppn.predict(
    np.array([xx.ravel(), yy.ravel()]).T
)

Z = Z.reshape(xx.shape)

plt.contourf(xx, yy, Z, alpha=0.3)

plt.scatter(
    X_test_std[:, 0],
    X_test_std[:, 1],
    c=y_test,
    marker='s',
    edgecolor='k'
)

plt.title('Perceptron Decision Boundary (Test Data)')
plt.xlabel('Sepal length (standardized)')
plt.ylabel('Petal length (standardized)')
plt.show()
