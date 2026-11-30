"""Train, compare and save the ticket classifier. Run: python -m app.train"""
import json
import os
import subprocess
import sys
import time

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from .data import LABELS, generate

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "model")


def vec():
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, lowercase=True)


def candidates():
    return {
        "Naive Bayes": Pipeline([("tfidf", vec()), ("clf", MultinomialNB(alpha=0.3))]),
        "Linear SVM": Pipeline([("tfidf", vec()), ("clf", LinearSVC(C=1.0))]),
        "Logistic regression": Pipeline([("tfidf", vec()), ("clf", LogisticRegression(C=10, max_iter=2000))]),
    }


def run(n_per_class=300, seed=7, out=OUT):
    X0, y0 = generate(n_per_class, seed)
    seen, X, y = set(), [], []
    for a, b in zip(X0, y0):  # drop exact repeats so no test text also appears in training
        if a not in seen:
            seen.add(a); X.append(a); y.append(b)
    removed = len(X0) - len(X)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    table = []
    for name, pipe in candidates().items():
        pred = cross_val_predict(pipe, X_tr, y_tr, cv=skf)
        table.append({
            "model": name,
            "cv_accuracy": round(accuracy_score(y_tr, pred), 4),
            "cv_macro_f1": round(f1_score(y_tr, pred, average="macro"), 4),
        })
    # Served model is logistic regression: it gives probabilities and per-word contributions.
    final = candidates()["Logistic regression"]
    final.fit(X_tr, y_tr)
    pred = final.predict(X_te)
    p, r, f, s = precision_recall_fscore_support(y_te, pred, labels=LABELS, zero_division=0)
    cm = confusion_matrix(y_te, pred, labels=LABELS)
    metrics = {
        "dataset": {"kind": "synthetic (fictional tickets generated from phrase pools)", "train": len(X_tr),
                    "test": len(X_te), "classes": LABELS, "seed": seed, "generated": len(X0), "duplicates_removed": removed},
        "comparison": table,
        "served_model": "Logistic regression (TF-IDF unigrams+bigrams)",
        "test_accuracy": round(accuracy_score(y_te, pred), 4),
        "test_macro_f1": round(f1_score(y_te, pred, average="macro"), 4),
        "per_class": [{"label": l, "precision": round(float(p[i]), 3), "recall": round(float(r[i]), 3),
                       "f1": round(float(f[i]), 3), "support": int(s[i])} for i, l in enumerate(LABELS)],
        "confusion_matrix": cm.tolist(),
        "trained_at": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
        "note": "Scores come from generated template text, so they overstate real-world accuracy.",
    }
    os.makedirs(out, exist_ok=True)
    joblib.dump(final, os.path.join(out, "model.joblib"))
    with open(os.path.join(out, "metrics.json"), "w") as fh:
        json.dump(metrics, fh, indent=1)
    return metrics


if __name__ == "__main__":
    m = run()
    print(json.dumps({k: m[k] for k in ("comparison", "test_accuracy", "test_macro_f1")}, indent=1))
