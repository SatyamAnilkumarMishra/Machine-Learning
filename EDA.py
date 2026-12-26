
# Exploratory Data Analysis (EDA) - Titanic Dataset

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# 1. Load and explore dataset
df = pd.read_csv("titanic.csv")

print("First 5 Records:")
print(df.head())

print("\nDataset Information:")
df.info()

print("\nStatistical Summary:")
print(df.describe())

# 2. Handle missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Fill numerical missing values with median
if 'Age' in df.columns:
    df['Age'] = df['Age'].fillna(df['Age'].median())

# Fill categorical missing values with mode
if 'Embarked' in df.columns:
    df['Embarked'] = df['Embarked'].fillna(
        df['Embarked'].mode()[0]
    )

print("\nMissing Values After Handling:")
print(df.isnull().sum())

# 3. Analyze categorical variables

# Survival count
sns.countplot(data=df, x='Survived')
plt.title("Survival Count")
plt.show()

# Survival by gender
sns.countplot(data=df, x='Sex', hue='Survived')
plt.title("Survival by Sex")
plt.show()

# Survival by passenger class
sns.countplot(data=df, x='Pclass', hue='Survived')
plt.title("Survival by Passenger Class")
plt.show()

# 4. Analyze numerical variables

# Age distribution
sns.histplot(data=df, x='Age', kde=True)
plt.title("Age Distribution")
plt.show()

# Fare distribution
sns.histplot(data=df, x='Fare', kde=True)
plt.title("Fare Distribution")
plt.show()

# Age distribution by gender and class
sns.violinplot(
    data=df,
    x='Pclass',
    y='Age',
    hue='Sex'
)
plt.title("Age by Passenger Class and Sex")
plt.show()

# 5. Find relationships between features

# Correlation heatmap
plt.figure(figsize=(10, 6))
sns.heatmap(
    df.corr(numeric_only=True),
    annot=True,
    cmap='coolwarm',
    fmt='.2f'
)
plt.title("Correlation Heatmap")
plt.show()

# Pair plot
sns.pairplot(
    df[['Survived', 'Pclass', 'Age', 'Fare', 'SibSp', 'Parch']].dropna(),
    hue='Survived'
)
plt.show()

print("\nEDA Completed Successfully!")
