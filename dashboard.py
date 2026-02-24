import streamlit as st
import pandas as pd

st.title("AI Mental Health Sentiment Analyzer Dashboard")
df = pd.read_csv("data/messages_dataset.csv")

st.write("Dataset Preview:")
st.dataframe(df.head(10))

label_counts = df["label"].value_counts()
st.bar_chart(label_counts)