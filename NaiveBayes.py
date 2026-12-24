# Import libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
# Load dataset
data = pd.read_csv("spam.csv", encoding='latin-1')
# Select required columns
data = data[['v1', 'v2']]
data.columns = ['label', 'message']
# Convert labels to numeric
data['label'] = data['label'].map({'ham': 0, 'spam': 1})
# Split data
X_train, X_test, y_train, y_test = train_test_split(
data['message'], data['label'], test_size=0.2, random_state=42
)
# Vectorization
vectorizer = CountVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)
# Train model
model = MultinomialNB()
model.fit(X_train_vec, y_train)
# Predict
y_pred = model.predict(X_test_vec)
# Performance
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
# User input
msg = input("\nEnter a message: ")
msg_vec = vectorizer.transform([msg])
result = model.predict(msg_vec)[0]
# Output result
if result == 1:
print("SPAM")
else:
print("NOT SPAM")
