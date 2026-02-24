import pandas as pd
import random
import os

os.makedirs("data", exist_ok=True)

# Sample mental health messages
messages = [
    "I feel anxious all the time",
    "Life is stressful and overwhelming",
    "I feel happy today",
    "I am very sad and depressed",
    "Feeling hopeless about everything",
    "Excited about my new project",
    "Worried about my exams",
    "Feeling relaxed and calm",
]

labels = ["stress", "stress", "positive", "depression", "depression", "positive", "stress", "positive"]

data = []

for _ in range(2000):  # large dataset
    idx = random.randint(0, len(messages) - 1)
    data.append([messages[idx], labels[idx]])

df = pd.DataFrame(data, columns=["message", "label"])
df.to_csv("data/messages_dataset.csv", index=False)
print("Dataset generated at data/messages_dataset.csv")