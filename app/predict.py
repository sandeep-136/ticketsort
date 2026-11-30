import json
import os

import joblib
import numpy as np

from .data import LABELS

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "model")
_cache = {}


def load():
    if "pipe" not in _cache:
        _cache["pipe"] = joblib.load(os.path.join(MODEL_DIR, "model.joblib"))
        with open(os.path.join(MODEL_DIR, "metrics.json")) as fh:
            _cache["metrics"] = json.load(fh)
    return _cache["pipe"], _cache["metrics"]


def classify(text, top_k=5):
    pipe, _ = load()
    tfidf, clf = pipe.named_steps["tfidf"], pipe.named_steps["clf"]
    x = tfidf.transform([text])
    probs = clf.predict_proba(x)[0]
    classes = list(clf.classes_)
    best = int(np.argmax(probs))
    names = tfidf.get_feature_names_out()
    row = x.tocoo()
    contrib = []
    for idx, val in zip(row.col, row.data):
        contrib.append((names[idx], float(clf.coef_[best][idx] * val)))
    contrib.sort(key=lambda t: -t[1])
    top = [{"term": t, "weight": round(w, 3)} for t, w in contrib[:top_k] if w > 0]
    known = int(x.nnz)
    return {
        "label": classes[best],
        "confidence": round(float(probs[best]), 4),
        "probabilities": {c: round(float(p), 4) for c, p in sorted(zip(classes, probs), key=lambda t: -t[1])},
        "top_terms": top,
        "known_terms": known,
        "low_confidence": bool(probs[best] < 0.5 or known < 2),
    }
