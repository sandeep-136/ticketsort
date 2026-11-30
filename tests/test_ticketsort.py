import os
import re
import tempfile

import pytest
from fastapi.testclient import TestClient

from app import data, predict, train


@pytest.fixture(scope="session", autouse=True)
def trained():
    d = tempfile.mkdtemp()
    m = train.run(n_per_class=150, out=d)
    predict.MODEL_DIR = d
    predict._cache.clear()
    return m


def test_generator_is_deterministic_and_balanced():
    a = data.generate(40, seed=3)
    b = data.generate(40, seed=3)
    assert a == b
    assert all(a[1].count(l) == 40 for l in data.LABELS)


def test_generator_varies_text():
    X, _ = data.generate(50, seed=1)
    assert len(set(X)) > 150


def test_split_has_no_repeated_text(trained):
    X, _ = data.generate(150, seed=7)
    d = trained["dataset"]
    assert d["generated"] == len(X)
    assert d["train"] + d["test"] == len(set(X))
    assert d["duplicates_removed"] == len(X) - len(set(X))


def test_metrics_shape(trained):
    assert 0.5 < trained["test_accuracy"] <= 1
    assert len(trained["confusion_matrix"]) == 5
    assert sum(sum(r) for r in trained["confusion_matrix"]) == trained["dataset"]["test"]
    assert {r["model"] for r in trained["comparison"]} == {"Naive Bayes", "Linear SVM", "Logistic regression"}


def test_model_beats_majority_baseline(trained):
    assert trained["test_accuracy"] > 0.2 + 0.4


@pytest.mark.parametrize("text,label", [
    ("I was charged twice for my subscription, please refund the payment", "billing"),
    ("The app crashes with an error when I upload a file", "technical_issue"),
    ("I cannot log in, the password reset email never arrived", "account_access"),
    ("It would be great if you could add a dark mode", "feature_request"),
    ("Do you offer a discount for students?", "general_question"),
])
def test_obvious_examples(text, label):
    assert predict.classify(text)["label"] == label


def test_probabilities_sum_to_one_and_terms_explain():
    r = predict.classify("I need a refund for the payment on my invoice")
    assert abs(sum(r["probabilities"].values()) - 1) < 1e-3
    assert r["label"] == "billing"
    assert r["top_terms"] and all(t["weight"] > 0 for t in r["top_terms"])


def test_gibberish_is_flagged_low_confidence():
    r = predict.classify("zxqv blorp flarn")
    assert r["known_terms"] == 0 and r["low_confidence"] is True


def test_api():
    from app.main import app
    c = TestClient(app)
    assert c.get("/api/health").json()["ok"] is True
    r = c.post("/api/classify", json={"text": "my payment failed and I want a refund"})
    assert r.status_code == 200 and r.json()["label"] == "billing"
    assert c.post("/api/classify", json={"text": " "}).status_code == 400
    assert c.post("/api/classify", json={"text": "x" * 2001}).status_code == 400
    assert c.get("/api/metrics").json()["dataset"]["classes"] == data.LABELS
    assert c.get("/").status_code == 200
