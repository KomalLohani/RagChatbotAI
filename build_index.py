import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
import pickle

# Load documents
with open("data/documents.txt", "r") as f:
    documents = [line.strip() for line in f.readlines() if line.strip()]

# Load embedding model
embed_model = SentenceTransformer('all-MiniLM-L6-v2')

# Generate embeddings
doc_embeddings = embed_model.encode(documents, convert_to_numpy=True)

# Create FAISS index
d = doc_embeddings.shape[1]
index = faiss.IndexFlatL2(d)
index.add(np.array(doc_embeddings))

# Save FAISS index
with open("embeddings/faiss_index.pkl", "wb") as f:
    pickle.dump((index, documents), f)

print(f"FAISS index created with {len(documents)} documents.")
