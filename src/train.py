print("🚀 TRAIN.PY IS RUNNING")

import os
import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from preprocessing import clean_text


def train_models():
    print("Loading data...")

    # ✅ Load dataset
    df = pd.read_csv('data/reviews.csv')
    print("Label distribution:")
    print(df['label'].value_counts())

    # ✅ FIX 1: Convert labels (CG = Fake → 1, OR = Genuine → 0)
    df['label'] = df['label'].map({'OR': 0, 'CG': 1})

    # ✅ FIX 2: Use correct column name (text_)
    df = df.dropna(subset=['text_', 'label'])

    print("Cleaning text...")
    df['cleaned_review'] = df['text_'].apply(clean_text)

    print("Vectorizing text...")

    y = df['label']

    # ✅ Split FIRST (correct)
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        df['cleaned_review'], y, test_size=0.2, random_state=42
    )

    # ✅ Then vectorize (correct ML practice)
    vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1,2), min_df=2)
    X_train = vectorizer.fit_transform(X_train_text)
    X_test = vectorizer.transform(X_test_text)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
    }

    best_model = None
    best_f1 = 0
    best_name = ""

    print("\n--- Model Performance ---")
    for name, model in models.items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        acc = accuracy_score(y_test, predictions)
        prec = precision_score(y_test, predictions, zero_division=0)
        rec = recall_score(y_test, predictions, zero_division=0)
        f1 = f1_score(y_test, predictions, zero_division=0)

        print(f"{name}:")
        print(f"  Accuracy:  {acc:.2f}")
        print(f"  Precision: {prec:.2f}")
        print(f"  Recall:    {rec:.2f}")
        print(f"  F1-Score:  {f1:.2f}\n")

        # Save best model
        if f1 >= best_f1:
            best_f1 = f1
            best_model = model
            best_name = name

    print(f"Saving best model ({best_name}) to /models...")

    # ✅ FIX 3: Correct path
    os.makedirs('models', exist_ok=True)
    joblib.dump(best_model, 'models/best_model.pkl')
    joblib.dump(vectorizer, 'models/tfidf_vectorizer.pkl')

    print("Training complete! ✅")


if __name__ == "__main__":
    train_models()