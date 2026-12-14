"""Baseline reproduction and fair model comparison for the WELFake dataset."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "data" / "WELFake_Dataset.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"


def load_dataset(path: Path) -> tuple[pd.Series, pd.Series]:
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}. Put WELFake_Dataset.csv in the data/ folder; see data/README.md."
        )
    df = pd.read_csv(path)
    missing = {"title", "text", "label"} - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(sorted(missing))}")
    df = df.fillna("")
    x = df["title"].astype(str) + " " + df["text"].astype(str)
    y = pd.to_numeric(df["label"], errors="raise").astype(int)
    labels = set(y.unique())
    if labels != {0, 1}:
        raise ValueError(f"Expected binary labels 0 and 1; found {sorted(labels)}")
    if len(x) < 10:
        raise ValueError("Dataset has too few rows for a stratified train/test split.")
    return x, y


def build_pipeline(classifier: Any) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english", max_features=100_000, ngram_range=(1, 2))),
        ("classifier", classifier),
    ])


def baseline_pipeline() -> Pipeline:
    # Intentionally matches the notebook's default vectorizer and LogisticRegression.
    return Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english")),
        ("classifier", LogisticRegression()),
    ])


def metric_record(name: str, estimator: Any, x_test: Any, y_test: Any) -> dict[str, Any]:
    predicted = estimator.predict(x_test)
    result: dict[str, Any] = {
        "model": name,
        "accuracy": float(accuracy_score(y_test, predicted)),
        "precision": float(precision_score(y_test, predicted, zero_division=0)),
        "recall": float(recall_score(y_test, predicted, zero_division=0)),
        "f1": float(f1_score(y_test, predicted, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test, predicted, labels=[0, 1]).tolist(),
        "classification_report": classification_report(
            y_test, predicted, labels=[0, 1], target_names=["fake (0)", "real (1)"],
            output_dict=True, zero_division=0,
        ),
    }
    if hasattr(estimator, "predict_proba"):
        score = estimator.predict_proba(x_test)[:, 1]
        result["roc_auc"] = float(roc_auc_score(y_test, score))
    elif hasattr(estimator, "decision_function"):
        score = estimator.decision_function(x_test)
        result["roc_auc"] = float(roc_auc_score(y_test, score))
    else:
        score = None
        result["roc_auc"] = None
    result["roc_curve"] = None
    if score is not None:
        false_positive, true_positive, _ = roc_curve(y_test, score, pos_label=1)
        result["roc_curve"] = [
            {"fpr": float(x), "tpr": float(y)}
            for x, y in zip(false_positive, true_positive)
        ]
    return result


def model_searches() -> list[tuple[str, Pipeline, dict[str, list[Any]]]]:
    # Each candidate uses the same data split, TF-IDF representation, 3-fold CV,
    # and F1 scoring. Grids are intentionally small enough for a local laptop.
    return [
        ("Logistic Regression", build_pipeline(LogisticRegression(max_iter=1000)), {
            "classifier__C": [0.5, 1.0, 2.0],
        }),
        ("Linear SVM", build_pipeline(LinearSVC()), {
            "classifier__C": [0.5, 1.0, 2.0],
        }),
        ("Multinomial Naive Bayes", build_pipeline(MultinomialNB()), {
            "classifier__alpha": [0.1, 0.5, 1.0],
        }),
        ("Random Forest", build_pipeline(RandomForestClassifier(random_state=42, n_jobs=1)), {
            "classifier__n_estimators": [100],
            "classifier__max_features": ["sqrt", "log2"],
            "classifier__min_samples_leaf": [1, 2],
        }),
        ("Passive Aggressive (PA-I)", build_pipeline(SGDClassifier(
            loss="hinge", penalty=None, learning_rate="pa1", eta0=1.0,
            random_state=42, max_iter=2000, tol=1e-3,
        )), {
            "classifier__eta0": [0.5, 1.0, 2.0],
        }),
    ]


def run_experiment(data_path: Path = DEFAULT_DATA, cv_folds: int = 3) -> dict[str, Any]:
    x, y = load_dataset(data_path)
    raw = pd.read_csv(data_path)
    missing_values = {column: int(count) for column, count in raw.isna().sum().items()}
    duplicate_rows = int(raw.duplicated().sum())
    empty_text_rows = int(((raw["title"].fillna("").astype(str).str.strip() == "") & (raw["text"].fillna("").astype(str).str.strip() == "")).sum())
    # Reproduce the notebook's unstratified 80/20 split exactly for its baseline.
    x_train_old, x_test_old, y_train_old, y_test_old = train_test_split(
        x, y, test_size=0.2, random_state=42
    )
    old_baseline = baseline_pipeline().fit(x_train_old, y_train_old)
    baseline_result = metric_record("Notebook baseline (reproduction)", old_baseline, x_test_old, y_test_old)

    # Use a stratified holdout for a robust, shared comparison of all five tuned candidates.
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    rows: list[dict[str, Any]] = []
    searches: dict[str, GridSearchCV] = {}
    for name, pipeline, grid in model_searches():
        search = GridSearchCV(
            pipeline, grid, scoring="f1", cv=cv, n_jobs=2,
            refit=True, error_score="raise", return_train_score=False,
        )
        search.fit(x_train, y_train)
        searches[name] = search
        row = metric_record(name, search.best_estimator_, x_test, y_test)
        row["cv_best_f1"] = float(search.best_score_)
        row["best_params"] = search.best_params_
        rows.append(row)

    # Select by training-only CV score; reserve the holdout for final reporting.
    best = max(rows, key=lambda item: item["cv_best_f1"])
    selected = searches[best["model"]].best_estimator_
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": selected, "model_name": best["model"], "labels": {0: "Fake", 1: "Real"}}, MODEL_DIR / "truthlens_model.joblib")
    report = {
        "dataset": data_path.name,
        "rows": len(x),
        "label_counts": {str(k): int(v) for k, v in y.value_counts().sort_index().items()},
        "data_quality": {
            "missing_values_by_column": missing_values,
            "exact_duplicate_rows": duplicate_rows,
            "rows_with_empty_title_and_text": empty_text_rows,
            "text_length_characters": {"min": int(x.str.len().min()), "median": float(x.str.len().median()), "max": int(x.str.len().max())},
            "duplicates_removed": False,
        },
        "random_state": 42,
        "comparison_split": "stratified 80/20 holdout; tuning only on training split",
        "cv": f"{cv_folds}-fold StratifiedKFold, shuffled, random_state=42; selection metric=F1; parallel jobs=2",
        "baseline": baseline_result,
        "models": rows,
        "selected_model": best["model"],
    }
    (REPORT_DIR / "model_comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    pd.DataFrame([{k: row.get(k) for k in ("model", "accuracy", "precision", "recall", "f1", "roc_auc", "cv_best_f1", "best_params")} for row in rows]).to_csv(REPORT_DIR / "model_comparison.csv", index=False)
    metadata = {
        "model_name": best["model"],
        "model_version": "1.0.0",
        "dataset": data_path.name,
        "rows": len(x),
        "selected_metrics": {key: best.get(key) for key in ("accuracy", "precision", "recall", "f1", "roc_auc", "cv_best_f1")},
        "training_configuration": {"random_state": 42, "test_size": 0.2, "cv_folds": cv_folds, "selection_metric": "f1", "text_fields": ["title", "text"]},
    }
    (MODEL_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--cv-folds", type=int, default=3)
    args = parser.parse_args()
    if args.cv_folds < 2:
        parser.error("--cv-folds must be at least 2")
    try:
        report = run_experiment(args.data, args.cv_folds)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(f"Notebook baseline accuracy: {report['baseline']['accuracy']:.4f}")
    print(f"Selected model: {report['selected_model']}")
    for row in report["models"]:
        print(f"{row['model']}: accuracy={row['accuracy']:.4f}, F1={row['f1']:.4f}, ROC-AUC={row['roc_auc']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

