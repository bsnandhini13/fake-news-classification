from pathlib import Path

import pandas as pd
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline

from ml.src.explain import explain_text
from ml.src.train import baseline_pipeline, build_pipeline, load_dataset, metric_record, model_searches


def test_baseline_matches_notebook_defaults():
    model = baseline_pipeline()
    assert isinstance(model.named_steps["tfidf"], TfidfVectorizer)
    assert model.named_steps["tfidf"].stop_words == "english"
    assert isinstance(model.named_steps["classifier"], LogisticRegression)
    assert model.named_steps["classifier"].get_params()["C"] == 1.0


def test_dataset_validation_and_text_join(tmp_path: Path):
    path = tmp_path / "sample.csv"
    pd.DataFrame({"title": ["Title", None] * 5, "text": ["Body", "Text"] * 5, "label": [0, 1] * 5}).to_csv(path, index=False)
    x, y = load_dataset(path)
    assert x.iloc[0] == "Title Body"
    assert len(x) == 10 and set(y) == {0, 1}


def test_missing_and_invalid_dataset_errors(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path / "missing.csv")
    bad = tmp_path / "bad.csv"
    pd.DataFrame({"text": ["x"] * 10, "label": [0, 1] * 5}).to_csv(bad, index=False)
    with pytest.raises(ValueError, match="missing required columns"):
        load_dataset(bad)


def test_model_suite_and_metrics_include_five_algorithms():
    suite = model_searches()
    assert len(suite) >= 5
    assert len({name for name, _, _ in suite}) == len(suite)
    assert any("Passive Aggressive" in name for name, _, _ in suite)
    x = ["fake story", "real report", "false claim", "verified report"] * 4
    y = [0, 1, 0, 1] * 4
    model = build_pipeline(LogisticRegression()).fit(x, y)
    metrics = metric_record("test", model, x, y)
    assert all(key in metrics for key in ("precision", "recall", "f1", "confusion_matrix", "roc_auc"))
    assert len(metrics["confusion_matrix"]) == 2
    margin_model = build_pipeline(LinearSVC()).fit(x, y)
    margin_metrics = metric_record("svm", margin_model, x, y)
    assert margin_metrics["roc_auc"] is not None
    assert margin_metrics["roc_curve"]


def test_explanation_returns_ranked_words():
    x = ["verified report", "real source", "fake claim", "false story"] * 4
    y = [1, 1, 0, 0] * 4
    model = build_pipeline(LogisticRegression()).fit(x, y)
    explanation = explain_text(model, "verified false source")
    assert explanation["method"] == "TF-IDF feature contribution"
    assert explanation["words"]
    assert {word["word"] for word in explanation["words"]} <= {"verified", "false", "source"}


def test_tree_model_explanation_uses_local_ablation():
    x = ["verified report", "real source", "fake claim", "false story"] * 4
    y = [1, 1, 0, 0] * 4
    model = build_pipeline(RandomForestClassifier(n_estimators=8, random_state=42)).fit(x, y)
    explanation = explain_text(model, "verified false source")
    assert explanation["method"] == "local token ablation"
    assert explanation["words"]

