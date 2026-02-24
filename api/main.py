from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np
from services.alert_engine import generate_alert

app = FastAPI(title="AI Mental Health Sentiment Analyzer")

model = joblib.load("models/sentiment_model.pkl")
vectorizer = joblib.load("models/vectorizer.pkl")

class MessageInput(BaseModel):
    message: str

@app.post("/predict-sentiment")
def predict(input: MessageInput):
    vect = vectorizer.transform([input.message])
    label = model.predict(vect)[0]
    alert = generate_alert(label)
    return {"label": label, "alert_level": alert}