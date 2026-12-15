import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from src.pipeline import check_answer

# 1. Load test data
df = pd.read_csv("data/test.csv")
df["label"] = df["label"].str.strip()

# 2. Run the detector on every answer
trust_scores = []
details = []
for i, row in df.iterrows():
    results, trust = check_answer(row["ai_answer"])
    trust_scores.append(trust)
    details.append(", ".join(r["label"] for r in results))
    print(f"[{i+1}/{len(df)}] trust={trust:.2f} | {row['label']} | {row['ai_answer']}")

df["trust"] = trust_scores
df["claim_verdicts"] = details

# 3. Try different thresholds
print("\n=== Threshold comparison ===")
best_t, best_acc = 0.5, 0
for t in [0.3, 0.5, 0.7, 0.9]:
    preds = ["correct" if s >= t else "hallucinated" for s in df["trust"]]
    acc = accuracy_score(df["label"], preds)
    print(f"threshold {t}: accuracy {acc:.2f}")
    if acc > best_acc:
        best_t, best_acc = t, acc

# 4. Full report at the best threshold
print(f"\n=== Report at threshold {best_t} ===")
df["predicted"] = ["correct" if s >= best_t else "hallucinated" for s in df["trust"]]
print(classification_report(df["label"], df["predicted"], zero_division=0))
print("Confusion matrix (rows = actual, cols = predicted):")
print(confusion_matrix(df["label"], df["predicted"], labels=["correct", "hallucinated"]))

# 5. Show the mistakes
wrong = df[df["label"] != df["predicted"]]
print(f"\n=== Wrong predictions ({len(wrong)}) ===")
print(wrong[["ai_answer", "label", "predicted", "trust", "claim_verdicts"]].to_string())

# 6. Save everything
df.to_csv("data/results.csv", index=False)
print("\nSaved to data/results.csv")