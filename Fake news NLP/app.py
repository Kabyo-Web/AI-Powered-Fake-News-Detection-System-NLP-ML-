import streamlit as st
import pandas as pd
import re
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.model_selection import train_test_split

# Custom CSS for styling
st.markdown("""
    <style>
    .stApp { background-color: #f0f2f6; color: black; }
    .title-text { color: #000000; font-weight: bold; }
    .stButton>button { color: white; background-color: #ff6e40; border-radius: 10px; }
    div[data-testid="stMarkdownContainer"] { color: black; }
    </style>
    """, unsafe_allow_html=True)

# Function to load and train
@st.cache_resource
def get_model():
    # File paths
    fake_df = pd.read_csv("Fake.csv")
    true_df = pd.read_csv("True.csv")
    
    # Labeling
    fake_df["label"] = 0
    true_df["label"] = 1
    
    # Merging
    df = pd.concat([fake_df, true_df]).sample(frac=1).reset_index(drop=True)
    
    # TF-IDF Vectorizer with more flexible parameters
    tfidf = TfidfVectorizer(stop_words='english', max_df=0.7)
    X = tfidf.fit_transform(df['text'].fillna('').astype(str))
    y = df['label']
    
    # Training Model
    model = PassiveAggressiveClassifier(max_iter=50)
    model.fit(X, y)
    return model, tfidf

# UI Section
st.markdown("<h1 class='title-text'>📰 AI Fake News Detector</h1>", unsafe_allow_html=True)

try:
    model, tfidf = get_model()
    news = st.text_area("Paste the news article below:", height=150)
    
    if st.button("Predict Authenticity"):
        if news.strip():
            # Process input
            vector_input = tfidf.transform([news])
            prediction = model.predict(vector_input)
            
            if prediction[0] == 0:
                st.error("🚨 Result: This news appears to be FAKE.")
            else:
                st.success("✅ Result: This news appears to be REAL.")
        else:
            st.warning("Please enter some text first!")
            
except Exception as e:
    st.error(f"An error occurred: {e}. Please ensure 'Fake.csv' and 'True.csv' are in the same folder.")

# Sidebar info
st.sidebar.title("Model Info")
st.sidebar.info("Model: Passive Aggressive Classifier\nAccuracy: Depends on input style.")