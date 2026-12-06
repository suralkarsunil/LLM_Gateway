"""Train the router classifier.

Input CSV (data/labeled.csv): columns `query`, `needs_large` (0/1).
`needs_large` = 1 when the small model's answer was judged worse than GPT-4o's
(you generate these labels in the benchmark step, Phase 3).

Usage: python -m scripts.train_router data/labeled.csv data/router.joblib
"""
import sys

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import cross_val_score, train_test_split

from app.router import extract_features


def main(csv_path: str, out_path: str):
    df = pd.read_csv(csv_path)
    X = [extract_features(q) for q in df["query"]]
    y = df["needs_large"].astype(int)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    candidates = {"logreg": LogisticRegression(max_iter=1000, class_weight="balanced"),
                  "gboost": GradientBoostingClassifier(random_state=42)}
    best_name, best = None, -1.0
    for name, m in candidates.items():
        score = cross_val_score(m, Xtr, ytr, cv=5, scoring="f1").mean()
        print(f"{name}: CV F1 = {score:.3f}")
        if score > best:
            best_name, best = name, score
    model = candidates[best_name].fit(Xtr, ytr)
    print(f"\nBest: {best_name}\n", classification_report(yte, model.predict(Xte)))
    joblib.dump(model, out_path)
    print("saved ->", out_path)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
