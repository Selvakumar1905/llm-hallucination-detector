from src.pipeline import check_answer

answer = "Python was created by Guido van Rossum. It was released in 1991."
results, trust = check_answer(answer)

for r in results:
    print(r["claim"], "->", r["label"])
print("Trust score:", trust)