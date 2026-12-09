# Step 1: Import libraries
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

# Step 2: Load Titanic dataset
df = pd.read_csv("https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv")

print("Initial shape:", df.shape)

# Step 3: Select columns of interest
data = df[['Age', 'Sex', 'Embarked', 'Fare']].copy()

print("\nMissing values before handling:")
print(data.isnull().sum())

# Step 4: Impute missing 'Age' with mean and 'Embarked' with mode

# Replace missing Age values with mean
imputer = SimpleImputer(strategy='mean')
data.loc[:, 'Age'] = imputer.fit_transform(data[['Age']])[:, 0]

# Replace missing Embarked values with mode
imputer_mode = SimpleImputer(strategy='most_frequent')
data.loc[:, 'Embarked'] = imputer_mode.fit_transform(data[['Embarked']])[:, 0]

print("\nMissing values after imputation:")
print(data.isnull().sum())

# Step 5: Encode categorical columns using One-Hot Encoding
data_encoded = pd.get_dummies(data, columns=['Sex', 'Embarked'])

print("\nFinal DataFrame after encoding:")
print(data_encoded.head())
