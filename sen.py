"""
Sentiment Analysis using Machine Learning
Classifies text as positive or negative sentiment using scikit-learn
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns

# Sample dataset (in practice, load from file or API)
data = {
    'text': [
        'I love this product, it is amazing!',
        'Terrible experience, would not recommend',
        'Best purchase I have ever made',
        'Waste of money, very disappointing',
        'Excellent quality and fast shipping',
        'Poor customer service and defective item',
        'Absolutely fantastic, exceeded expectations',
        'Not worth the price, very cheap quality',
        'Highly recommend to everyone',
        'Worst product ever, complete garbage',
        'Great value for money',
        'Horrible, broke after one day',
        'Perfect, exactly what I needed',
        'Awful, do not buy this',
        'Incredible, works perfectly'
    ] * 50,  # Replicate for larger dataset
    'sentiment': [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1] * 50
}

df = pd.DataFrame(data)

# Split dataset
X = df['text']
y = df['sentiment']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Vectorize text using TF-IDF
vectorizer = TfidfVectorizer(max_features=1000, ngram_range=(1, 2))
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Train Naive Bayes classifier
nb_model = MultinomialNB()
nb_model.fit(X_train_vec, y_train)
nb_pred = nb_model.predict(X_test_vec)
nb_accuracy = accuracy_score(y_test, nb_pred)

# Train Logistic Regression classifier
lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train_vec, y_train)
lr_pred = lr_model.predict(X_test_vec)
lr_accuracy = accuracy_score(y_test, lr_pred)

# Print results
print("=" * 60)
print("SENTIMENT ANALYSIS RESULTS")
print("=" * 60)
print(f"\nNaive Bayes Accuracy: {nb_accuracy:.4f}")
print(f"Logistic Regression Accuracy: {lr_accuracy:.4f}")

print("\nLogistic Regression Classification Report:")
print(classification_report(y_test, lr_pred, target_names=['Negative', 'Positive']))

# Confusion Matrix
cm = confusion_matrix(y_test, lr_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Negative', 'Positive'],
            yticklabels=['Negative', 'Positive'])
plt.title('Confusion Matrix - Logistic Regression')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.show()

# Predict sentiment for new text
def predict_sentiment(text):
    text_vec = vectorizer.transform([text])
    prediction = lr_model.predict(text_vec)[0]
    probability = lr_model.predict_proba(text_vec)[0]
    
    sentiment = 'Positive' if prediction == 1 else 'Negative'
    confidence = max(probability) * 100
    
    return sentiment, confidence

# Test with new examples
test_texts = [
    "This is absolutely wonderful!",
    "I hate this so much",
    "It's okay, nothing special"
]

print("\n" + "=" * 60)
print("PREDICTIONS FOR NEW TEXT")
print("=" * 60)
for text in test_texts:
    sentiment, confidence = predict_sentiment(text)
    print(f"\nText: '{text}'")
    print(f"Sentiment: {sentiment} (Confidence: {confidence:.2f}%)")
