from nltk.tokenize import sent_tokenize
from src.retriever import retrieve
from src.verifier import verify

def check_answer(answer):
    results = []
    for claim in sent_tokenize(answer):
        evidence = retrieve(claim)
        results.append({"claim": claim, **verify(claim, evidence)})

    supported = sum(r["label"] == "supported" for r in results)
    trust = supported / max(len(results), 1)
    return results, trust