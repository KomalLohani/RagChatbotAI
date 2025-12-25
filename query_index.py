import faiss
import pickle
from sentence_transformers import SentenceTransformer
import numpy as np

# Load FAISS index
with open("../embeddings/faiss_index.pkl", "rb") as f:
    index, documents = pickle.load(f)

# Load embedding model
embed_model = SentenceTransformer('all-MiniLM-L6-v2')

def query_index(query, top_k=2):
    query_emb = embed_model.encode([query], convert_to_numpy=True)
    distances, indices = index.search(np.array(query_emb), top_k)
    results = [documents[i] for i in indices[0]]
    return results

# Test
if __name__ == "__main__":
    q = "Which city is the capital of France?"
    print("Top documents:", query_index(q))
