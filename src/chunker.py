import os
from nltk.tokenize import sent_tokenize

def load_chunks(folder="docs", size=3):
    chunks = []
    for filename in os.listdir(folder):
        if not filename.endswith(".txt"):
            continue
        path = os.path.join(folder, filename)
        with open(path, encoding="utf-8") as f:
            text = f.read()
        sentences = sent_tokenize(text)
        for i in range(0, len(sentences), size):
            chunks.append({
                "text": " ".join(sentences[i:i + size]),
                "source": filename
            })
    return chunks