import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import os

# ===============================
# Setup
# ===============================
os.makedirs("models", exist_ok=True)

# ===============================
# Load dataset
# ===============================
df = pd.read_csv("data/courses.csv")

# ===============================
# CLEAN DATA (IMPORTANT)
# ===============================
# Replace NaN with empty string
df["title"] = df["title"].fillna("")
df["description"] = df["description"].fillna("")
df["skills"] = df["skills"].fillna("")

# Remove rows where ALL text fields are empty
df = df[
    (df["title"].str.strip() != "") |
    (df["description"].str.strip() != "") |
    (df["skills"].str.strip() != "")
]

print("Rows after cleaning:", len(df))

# ===============================
# Feature Engineering
# ===============================
df["content"] = (
    df["title"] + " " +
    df["description"] + " " +
    df["skills"]
)

# ===============================
# TF-IDF Vectorization
# ===============================
tfidf = TfidfVectorizer(
    stop_words="english",
    max_features=5000,
    ngram_range=(1, 2)
)

tfidf_matrix = tfidf.fit_transform(df["content"])

# ===============================
# Similarity Matrix
# ===============================
similarity = cosine_similarity(tfidf_matrix)

# ===============================
# Save models
# ===============================
pickle.dump(tfidf, open("models/tfidf.pkl", "wb"))
pickle.dump(similarity, open("models/similarity.pkl", "wb"))
pickle.dump(df, open("models/courses.pkl", "wb"))

print("✅ Training completed successfully")
