import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

def load_data():
    df = pd.read_csv("data/messages_dataset.csv")
    X = df["message"]
    y = df["label"]

    vectorizer = TfidfVectorizer(max_features=500)
    X_vect = vectorizer.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_vect, y, test_size=0.2, random_state=42, stratify=y
    )

    return X_train, X_test, y_train, y_test, vectorizer