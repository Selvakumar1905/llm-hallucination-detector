import numpy as np
import faiss
from nltk.tokenize import sent_tokenize
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

_embedder = None


def get_embedder():
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer("all-MiniLM-L6-v2")
    return _embedder


def read_file(uploaded):
    """Read text from an uploaded .txt / .md / .pdf file."""
    name = uploaded.name.lower()
    if name.endswith(".pdf"):
        reader = PdfReader(uploaded)
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    return uploaded.read().decode("utf-8", errors="ignore")


def chunk_text(text, source, size=3):
    """Split text into overlapping chunks of `size` sentences."""
    sentences = sent_tokenize(" ".join(text.split()))
    step = max(1, size - 1)
    chunks = []
    for i in range(0, len(sentences), step):
        piece = " ".join(sentences[i:i + size])
        if piece.strip():
            chunks.append({"text": piece, "source": source})
        if i + size >= len(sentences):
            break
    return chunks


def build_index(docs, size=3):
    """docs = list of (name, text). Returns (faiss_index, chunks)."""
    chunks = []
    for name, text in docs:
        chunks.extend(chunk_text(text, name, size))
    if not chunks:
        raise ValueError("No readable text found in the source document(s).")
    vectors = get_embedder().encode([c["text"] for c in chunks], normalize_embeddings=True)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(np.array(vectors, dtype="float32"))
    return index, chunks


def retrieve(index, chunks, claim, k=3):
    q = get_embedder().encode([claim], normalize_embeddings=True)
    _, ids = index.search(np.array(q, dtype="float32"), min(k, len(chunks)))
    return [chunks[i] for i in ids[0] if i != -1]