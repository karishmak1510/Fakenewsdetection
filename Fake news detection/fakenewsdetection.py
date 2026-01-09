import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# ----------------------------
# 1. Load dataset
# ----------------------------
# Replace 'news.csv' with the exact CSV filename
data = pd.read_csv("news_dataset.csv")

# ----------------------------
# 2. Handle missing text
# ----------------------------
data = data.dropna(subset=['text'])  # remove rows with missing text

# ----------------------------
# 3. Convert labels to numeric
# ----------------------------
# FAKE = 0, REAL = 1
data['label'] = data['label'].map({'FAKE': 0, 'REAL': 1})

# ----------------------------
# 4. Split data into train/test
# ----------------------------
X = data['text']
y = data['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ----------------------------
# 5. Convert text to vectors
# ----------------------------
vectorizer = CountVectorizer(stop_words='english')
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# ----------------------------
# 6. Train Naive Bayes model
# ----------------------------
model = MultinomialNB()
model.fit(X_train_vec, y_train)

# ----------------------------
# 7. Evaluate model
# ----------------------------
y_pred = model.predict(X_test_vec)
print("Model Accuracy:", accuracy_score(y_test, y_pred))

# ----------------------------
# 8. Predict user input continuously
# ----------------------------
print("\nType a news headline or text to check if it's Fake or Real.")
print("Type 'exit' to quit.\n")

while True:
    user_input = input("Enter news: ")
    if user_input.lower() == 'exit':
        print("Exiting...")
        break

    user_vec = vectorizer.transform([user_input])
    prediction = model.predict(user_vec)

    if prediction[0] == 1:
        print("Prediction: Real ✅\n")
    else:
        print("Prediction: Fake ❌\n")
