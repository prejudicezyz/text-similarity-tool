# main.py

from sentence_transformers import SentenceTransformer
import numpy as np

# -----------------------------
# 1. Load embedding model
# -----------------------------
model = SentenceTransformer('all-MiniLM-L6-v2')

# -----------------------------
# 2. Example corpus (replace later)
# -----------------------------
corpus = [
    "The Elden Ring was shattered, and its fragments scattered across the lands.",
    "A tarnished warrior rises to claim the throne.",
    "Magic in this world is powered by ancient glintstone sorcery.",
    "The knight drew his sword and faced the dragon.",
    "This item increases intelligence but reduces HP."
]

# -----------------------------
# 3. Pre-compute embeddings
# -----------------------------
corpus_embeddings = model.encode(corpus)

# -----------------------------
# 4. Cosine similarity function
# -----------------------------
def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

# -----------------------------
# 5. Search function
# -----------------------------
def search(query, top_k=3):
    query_vec = model.encode(query)

    scores = []
    for i, doc_vec in enumerate(corpus_embeddings):
        score = cosine_similarity(query_vec, doc_vec)
        scores.append((corpus[i], score))

    # sort by score
    scores.sort(key=lambda x: x[1], reverse=True)

    return scores[:top_k]

# -----------------------------
# 6. CLI interface
# -----------------------------
if __name__ == "__main__":
    print("\n🔎 Semantic Search Tool (type 'exit' to quit)\n")

    while True:
        query = input("Enter query: ")

        if query.lower() == "exit":
            break

        results = search(query)

        print("\nTop Matches:\n")
        for text, score in results:
            print(f"{score:.4f} | {text}")

        print("\n" + "-" * 50 + "\n")
