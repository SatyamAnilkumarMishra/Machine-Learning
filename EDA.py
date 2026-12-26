import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
# Load the datasets
df = pd.read_csv(&#39;titanic.csv&#39;)
# Display the first few rows of the training data

print(df.head())
# Get information about the dataset
print(df.info())
2. Handle Missing Values
 Identify Missing Data: Use isnull().sum() to find columns with missing values. 
 Impute Missing Values: Decide how to fill missing values (e.g., using the mean or
median for numerical columns like Age, or the mode for categorical columns
like Embarked). 
Code Example Python
# Check for missing values
print(df.isnull().sum())
# Fill missing Age values with the median age
df[&#39;Age&#39;].fillna(df[&#39;Age&#39;].median(), inplace=True)
# Fill missing Embarked values with the most frequent port
df[&#39;Embarked&#39;].fillna(df[&#39;Embarked&#39;].mode()[0], inplace=True)

3. Analyze Categorical Variables
 Bar Plots for Survival:
Use Seaborn&#39;s countplot to visualize the count of survivors and non-survivors. 
 Compare Categories:
Analyze the survival rates across different categories like gender (Sex) and passenger class
(Pclass). 
Code Example Python
# Survival by Sex
sns.countplot(x=&#39;Sex&#39;, hue=&#39;Survived&#39;, data=df)
plt.title(&#39;Survival by Sex&#39;)
plt.show()
# Survival by Pclass
sns.countplot(x=&#39;Pclass&#39;, hue=&#39;Survived&#39;, data=df)
plt.title(&#39;Survival by Pclass&#39;)
plt.show()
4. Analyze Numerical Variables
 Histograms and Distributions: Use histograms to see the distribution of Age and Fare. 
 Violin Plots: Create violin plots to understand the distribution of Age across
different Pclass and Sex. 

Code Example Python
# Distribution of Age
sns.histplot(df[&#39;Age&#39;], kde=True)
plt.title(&#39;Distribution of Age&#39;)
plt.show()
# Age distribution by Sex and Pclass
sns.violinplot(x=&#39;Pclass&#39;, y=&#39;Age&#39;, hue=&#39;Sex&#39;, data=df)
plt.title(&#39;Age Distribution by Pclass and Sex&#39;)
plt.show()
5. Find Relationships Between Features 
 Correlation Heatmap:
Create a correlation heatmap to visualize the relationships between numerical features.
 Pair Plots:
Use pairplot to visualize pairwise relationships between numerical variables.
Code Example Python
# Correlation heatmap of numerical features
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap=&#39;coolwarm&#39;)
plt.title(&#39;Correlation Heatmap&#39;)
plt.show()
