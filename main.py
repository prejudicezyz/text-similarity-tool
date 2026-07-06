# test1.py

import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------
# Corpus（can change into Wikipedia）
# ---------------------
corpus = [
    "Machine learning is a method of data analysis.",
    "Artificial intelligence transforms industries.",
    "Natural language processing helps computers understand text.",
    "Vector space models represent text numerically.",
    "Cosine similarity measures similarity between vectors."
]

# ---------------------
# TF-IDF
# ---------------------
vectorizer = TfidfVectorizer()
corpus_vecs = vectorizer.fit_transform(corpus)

# ---------------------
# Search
# ---------------------
def search(query, top_k=3):
    query_vec = vectorizer.transform([query])
    scores = cosine_similarity(query_vec, corpus_vecs)[0]

    results = list(zip(corpus, scores))
    results.sort(key=lambda x: x[1], reverse=True)

    return results[:top_k]

# ---------------------
# UI
# ---------------------
st.title("🔎 Semantic Search (Stable Version)")

query = st.text_input("Enter query:")
top_k = st.slider("Top K", 1, 5, 3)

if st.button("Search"):
    if not query:
        st.warning("Please enter query:")
    else:
        results = search(query, top_k)

        for i, (text, score) in enumerate(results):
            st.markdown(f"### Rank {i+1}")
            st.write(f"Score: {score:.4f}")
            st.write(text)
            st.divider()
