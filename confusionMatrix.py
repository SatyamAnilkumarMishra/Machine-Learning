
# Logistic Regression - Social Network Ads Dataset

# 1. Import Libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    roc_auc_score,
    log_loss,
    balanced_accuracy_score
)

# 2. Load Dataset
data_set = pd.read_csv("user_data.csv")

print("First 5 Records:")
print(data_set.head())

print("\nDataset Information:")
data_set.info()

print("\nMissing Values:")
print(data_set.isnull().sum())

# 3. Extract Independent and Dependent Variables
X = data_set.iloc[:, [2, 3]].values
y = data_set.iloc[:, 4].values

# 4. Split Dataset into Training and Testing Sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.25,
    random_state=0,
    stratify=y
)

print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))

# 5. Feature Scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 6. Create and Train Logistic Regression Model
classifier = LogisticRegression(random_state=0)

classifier.fit(X_train, y_train)

# 7. Predict Training and Testing Results
y_pred = classifier.predict(X_test)
y_pred_train = classifier.predict(X_train)

# Get prediction probabilities
y_prob = classifier.predict_proba(X_test)[:, 1]

# 8. Evaluation Function
def evaluate_model(y_true, y_pred, dataset_name, y_prob=None):

    print("\n", "=" * 65)
    print(dataset_name, "EVALUATION")
    print("=" * 65)

    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    tn, fp, fn, tp = cm.ravel()

    print("\nConfusion Matrix:")
    print(cm)

    # Basic Evaluation Metrics
    print("\nEvaluation Metrics:")

    print("Accuracy:",
          accuracy_score(y_true, y_pred))

    print("Precision:",
          precision_score(y_true, y_pred, zero_division=0))

    print("Recall:",
          recall_score(y_true, y_pred, zero_division=0))

    print("F1 Score:",
          f1_score(y_true, y_pred, zero_division=0))

    print("Specificity:",
          tn / (tn + fp) if (tn + fp) > 0 else 0)

    print("Balanced Accuracy:",
          balanced_accuracy_score(y_true, y_pred))

    # Classification Report
    print("\nClassification Report:")
    print(classification_report(
        y_true, y_pred,
        target_names=["Not Purchased", "Purchased"],
        zero_division=0
    ))

    # Probability-based metrics
    if y_prob is not None:
        print("ROC-AUC Score:",
              roc_auc_score(y_true, y_prob))

        print("Log Loss:",
              log_loss(y_true, y_prob))

    return cm


# 9. Evaluate Training Data
cm_train = evaluate_model(
    y_train,
    y_pred_train,
    "TRAINING DATA"
)

# 10. Evaluate Testing Data
cm_test = evaluate_model(
    y_test,
    y_pred,
    "TESTING DATA",
    y_prob
)

# 11. Visualize Training Confusion Matrix
plt.figure(figsize=(6, 4))

sns.heatmap(
    cm_train,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=["Not Purchased", "Purchased"],
    yticklabels=["Not Purchased", "Purchased"]
)

plt.title("Training Confusion Matrix")
plt.xlabel("Predicted Values")
plt.ylabel("Actual Values")
plt.show()

# 12. Visualize Testing Confusion Matrix
plt.figure(figsize=(6, 4))

sns.heatmap(
    cm_test,
    annot=True,
    fmt='d',
    cmap='Greens',
    xticklabels=["Not Purchased", "Purchased"],
    yticklabels=["Not Purchased", "Purchased"]
)

plt.title("Testing Confusion Matrix")
plt.xlabel("Predicted Values")
plt.ylabel("Actual Values")
plt.show()

# 13. ROC Curve
fpr, tpr, thresholds = roc_curve(y_test, y_prob)

auc = roc_auc_score(y_test, y_prob)

plt.figure(figsize=(6, 4))

plt.plot(
    fpr, tpr,
    label=f"Logistic Regression (AUC = {auc:.2f})"
)

plt.plot([0, 1], [0, 1], 'k--')

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.show()

# 14. Actual vs Predicted Results
print("\nActual vs Predicted:")

for actual, predicted in zip(y_test[:10], y_pred[:10]):
    print(f"Actual: {actual}, Predicted: {predicted}")

# 15. Predict New User Data
age = float(input("\nEnter User Age: "))
salary = float(input("Enter Estimated Salary: "))

new_user = np.array([[age, salary]])

# Apply the same scaling
new_user_scaled = scaler.transform(new_user)

# Prediction
prediction = classifier.predict(new_user_scaled)[0]

probability = classifier.predict_proba(new_user_scaled)[0][1]

print("\nPrediction Result:")

if prediction == 1:
    print("User is likely to purchase the car.")
else:
    print("User is unlikely to purchase the car.")

print("Purchase Probability:", round(probability * 100, 2), "%")

print("\nLogistic Regression Completed Successfully!")
