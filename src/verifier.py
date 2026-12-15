import numpy as np
from sentence_transformers import CrossEncoder

nli = CrossEncoder("cross-encoder/nli-deberta-v3-base")
LABELS = ["contradiction", "entailment", "neutral"]

def softmax(x):
    e = np.exp(x - np.max(x))
    return e / e.sum()

def verify(claim, evidence_chunks):
    result = {"label": "not found", "score": 0.0, "evidence": None}

    for ev in evidence_chunks:
        probs = softmax(nli.predict([(ev["text"], claim)])[0])
        label = LABELS[int(probs.argmax())]
        score = float(probs.max())

        if label == "entailment":
            if result["label"] != "supported" or score > result["score"]:
                result = {"label": "supported", "score": score, "evidence": ev}
        elif label == "contradiction" and result["label"] != "supported":
            if result["label"] != "contradicted" or score > result["score"]:
                result = {"label": "contradicted", "score": score, "evidence": ev}

    return result