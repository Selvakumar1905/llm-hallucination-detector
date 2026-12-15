import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from src.chunker import load_chunks

embedder = SentenceTransformer("all-MiniLM-L6-v2")
chunks = load_chunks("docs")

vectors = embedder.encode([c["text"] for c in chunks], normalize_embeddings=True)
index = faiss.IndexFlatIP(vectors.shape[1])
index.add(np.array(vectors, dtype="float32"))

def retrieve(claim, k=3):
    q = embedder.encode([claim], normalize_embeddings=True)
    scores, ids = index.search(np.array(q, dtype="float32"), k)
    return [chunks[i] for i in ids[0] if i != -1]