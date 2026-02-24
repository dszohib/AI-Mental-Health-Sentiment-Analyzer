from sklearn.ensemble import RandomForestClassifier
import joblib
from services.preprocess import load_data
import os

def train_model():
    X_train, X_test, y_train, y_test, vectorizer = load_data()
    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)

    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/sentiment_model.pkl")
    joblib.dump(vectorizer, "models/vectorizer.pkl")

    print("Sentiment model trained successfully.")

if __name__ == "__main__":
    train_model()