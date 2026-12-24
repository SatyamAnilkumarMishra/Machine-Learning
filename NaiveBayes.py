
# Naive Bayes Algorithm - Spam Detection

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

# 1. Load dataset
data = pd.read_csv("spam.csv", encoding="latin-1")

# 2. Select required columns
data = data[['v1', 'v2']]
data.columns = ['label', 'message']

# 3. Remove missing and duplicate records
data.dropna(inplace=True)
data.drop_duplicates(inplace=True)

# 4. Convert labels into numeric values
data['label'] = data['label'].map({
    'ham': 0,
    'spam': 1
})

# 5. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    data['message'],
    data['label'],
    test_size=0.2,
    random_state=42,
    stratify=data['label']
)

# 6. Convert text into numerical features
vectorizer = CountVectorizer(
    lowercase=True,
    stop_words='english',
    ngram_range=(1, 2)
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# 7. Train Naive Bayes model
model = MultinomialNB()
model.fit(X_train_vec, y_train)

# 8. Predict test data
y_pred = model.predict(X_test_vec)

# 9. Evaluate model
print("Accuracy:", accuracy_score(y_test, y_pred) * 100, "%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=['Ham', 'Spam'],
    zero_division=0
))

# 10. Test user input
print("\n--- Spam Detection ---")

msg = input("Enter a message: ").strip()

if msg:
    msg_vec = vectorizer.transform([msg])
    result = model.predict(msg_vec)[0]

    if result == 1:
        print("Result: SPAM MESSAGE")
    else:
        print("Result: NOT SPAM (HAM)")
else:
    print("Please enter a valid message.")
