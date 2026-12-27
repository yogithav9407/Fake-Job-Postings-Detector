import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

st.title("Fake Job Posting Detector")
st.write("Paste a job description to check its prediction.")

@st.cache_resource
def train_model():
    data = pd.read_csv("fake_job_postings.csv")

    data["text"] = (
        data["title"].fillna("") + " " +
        data["description"].fillna("") + " " +
        data["requirements"].fillna("")
    )

    X_train, _, y_train, _ = train_test_split(
        data["text"],
        data["fraudulent"],
        test_size=0.2,
        random_state=42,
        stratify=data["fraudulent"]
    )

    model = make_pipeline(
        TfidfVectorizer(stop_words="english", max_features=20000),
        LogisticRegression(max_iter=1000, class_weight="balanced")
    )
    model.fit(X_train, y_train)
    return model

job_text = st.text_area("Paste the job description here")

if st.button("Check Job"):
    if not job_text.strip():
        st.warning("Please paste a job description first.")
    else:
        model = train_model()
        prediction = model.predict([job_text])[0]

        if prediction == 1:
            st.error("The model predicts this job may be FAKE.")
        else:
            st.success("The model predicts this job may be REAL.")

        st.caption("This is a model prediction, not a guarantee. Verify the employer independently.")