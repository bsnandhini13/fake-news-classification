"""Word-level explanation for a trained linear/text classifier."""

from __future__ import annotations

import numpy as np


def explain_text(pipeline, text: str, limit: int = 8) -> dict:
    """Return token contributions; positive values support class 1 (Real)."""
    tfidf = pipeline.named_steps["tfidf"]
    classifier = pipeline.named_steps["classifier"]
    matrix = tfidf.transform([text])
    names = tfidf.get_feature_names_out()
    row = matrix.tocoo()
    if hasattr(classifier, "coef_"):
        weights = np.asarray(classifier.coef_).reshape(-1)
        contributions = [(str(names[i]), float(value * weights[i])) for i, value in zip(row.col, row.data)]
    elif hasattr(classifier, "feature_log_prob_"):
        weights = classifier.feature_log_prob_[1] - classifier.feature_log_prob_[0]
        contributions = [(str(names[i]), float(value * weights[i])) for i, value in zip(row.col, row.data)]
    elif hasattr(classifier, "predict_proba"):
        # Model-agnostic local ablation: remove one salient term at a time and
        # measure the change in the class-1 score. Limit work to 25 terms.
        salient = sorted(zip(row.col, row.data), key=lambda item: item[1], reverse=True)[:25]
        base = float(classifier.predict_proba(matrix)[0, 1])
        contributions = []
        for index, _ in salient:
            changed = matrix.copy().tolil()
            changed[0, index] = 0
            delta = base - float(classifier.predict_proba(changed.tocsr())[0, 1])
            contributions.append((str(names[index]), delta))
        method = "local token ablation"
    else:
        return {"method": "unavailable", "positive_for": "Real", "negative_for": "Fake", "words": []}
    contributions.sort(key=lambda pair: abs(pair[1]), reverse=True)
    return {
        "method": locals().get("method", "TF-IDF feature contribution"),
        "positive_for": "Real",
        "negative_for": "Fake",
        "words": [{"word": word, "contribution": score} for word, score in contributions[:limit]],
    }

