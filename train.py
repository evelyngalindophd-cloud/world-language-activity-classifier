"""Train and evaluate a small, interpretable activity-direction classifier."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "activities.csv"
RESULTS_DIR = ROOT / "results"
LABELS = ["SKILLBUILDING", "COMMUNICATIVE"]


def build_model() -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),
                    min_df=1,
                    sublinear_tf=True,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1_000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )


def export_top_features(model: Pipeline, count: int = 15) -> None:
    vectorizer = model.named_steps["tfidf"]
    classifier = model.named_steps["classifier"]
    names = vectorizer.get_feature_names_out()
    coefficients = classifier.coef_[0]
    positive_class = classifier.classes_[1]
    negative_class = classifier.classes_[0]

    rows = []
    for index in coefficients.argsort()[-count:][::-1]:
        rows.append({"label": positive_class, "feature": names[index], "weight": coefficients[index]})
    for index in coefficients.argsort()[:count]:
        rows.append({"label": negative_class, "feature": names[index], "weight": abs(coefficients[index])})
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "top_features.csv", index=False)


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    data = pd.read_csv(DATA_PATH)

    if len(data) != 60 or data["label"].value_counts().to_dict() != {
        "SKILLBUILDING": 30,
        "COMMUNICATIVE": 30,
    }:
        raise ValueError("Expected exactly 60 balanced examples.")

    model = build_model()
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    predictions = cross_val_predict(model, data["direction"], data["label"], cv=folds)

    accuracy = accuracy_score(data["label"], predictions)
    macro_f1 = f1_score(data["label"], predictions, average="macro")
    report = classification_report(data["label"], predictions, output_dict=True, zero_division=0)
    matrix = confusion_matrix(data["label"], predictions, labels=LABELS)

    metrics = {
        "evaluation": "5-fold stratified cross-validation",
        "examples": len(data),
        "class_distribution": data["label"].value_counts().to_dict(),
        "accuracy": round(float(accuracy), 4),
        "macro_f1": round(float(macro_f1), 4),
        "classification_report": report,
        "confusion_matrix_label_order": LABELS,
        "confusion_matrix": matrix.tolist(),
    }
    (RESULTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    reviewed = data.assign(predicted_label=predictions)
    reviewed["correct"] = reviewed["label"] == reviewed["predicted_label"]
    reviewed.to_csv(RESULTS_DIR / "cross_validated_predictions.csv", index=False)
    reviewed.loc[~reviewed["correct"]].to_csv(RESULTS_DIR / "errors.csv", index=False)

    ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=LABELS).plot(cmap="Blues")
    plt.title("Activity Classification: 5-Fold Cross-Validation")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=180)
    plt.close()

    model.fit(data["direction"], data["label"])
    export_top_features(model)

    print(f"Examples: {len(data)}")
    print(f"Accuracy: {accuracy:.3f}")
    print(f"Macro F1: {macro_f1:.3f}")
    print(f"Errors: {(~reviewed['correct']).sum()}")


if __name__ == "__main__":
    main()
