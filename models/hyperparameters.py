"""Compare classical sentiment hyperparameters on the saved validation split.

This fits CPU-only TF-IDF baselines and never looks at official or internal test
labels. It records validation scores, without changing the trained final model.
"""

import csv
import json
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline


ROOT = Path(__file__).resolve().parents[1]
LABELS = ("conflict", "negative", "neutral", "positive")


def baseline_input(row: dict[str, str]) -> str:
    """Use the same aspect suffix as the project's final classical baseline."""
    return f"{row['sentence']} [ASPECT] {row['aspect']}"


def main() -> None:
    """Fit six variants on training rows and score validation rows only."""
    with (ROOT / "data/aspect_sentiment_train.csv").open(
        newline="", encoding="utf-8"
    ) as handle:
        rows = list(csv.DictReader(handle))
    splits = json.loads((ROOT / "data/splits.json").read_text(encoding="utf-8"))

    train = [rows[index] for index in splits["train"]]
    validation = [rows[index] for index in splits["validation"]]
    x_train = [baseline_input(row) for row in train]
    y_train = [row["polarity"] for row in train]
    x_validation = [baseline_input(row) for row in validation]
    y_validation = [row["polarity"] for row in validation]

    candidates = []
    for ngram_range in ((1, 1), (1, 2)):
        for c_value in (0.1, 1.0, 10.0):
            model = make_pipeline(
                TfidfVectorizer(ngram_range=ngram_range, min_df=2),
                LogisticRegression(
                    C=c_value, max_iter=1000,
                    class_weight="balanced", random_state=42,
                ),
            )
            model.fit(x_train, y_train)
            predictions = model.predict(x_validation)
            result = {
                "ngram_range": list(ngram_range),
                "C": c_value,
                "validation_macro_f1": f1_score(
                    y_validation, predictions, labels=LABELS,
                    average="macro", zero_division=0,
                ),
                "validation_accuracy": accuracy_score(y_validation, predictions),
            }
            candidates.append(result)
            print(
                f"n-grams={ngram_range}, C={c_value:g}: "
                f"validation macro F1={result['validation_macro_f1']:.3f}"
            )

    summary = {
        "split": "2014 internal validation (gold aspects)",
        "train_rows": len(train),
        "validation_rows": len(validation),
        "fixed_settings": {
            "min_df": 2,
            "class_weight": "balanced",
            "max_iter": 1000,
            "random_state": 42,
        },
        "candidates": candidates,
        "best_by_validation_macro_f1": max(
            candidates, key=lambda row: row["validation_macro_f1"]
        ),
    }
    path = ROOT / "hyperparameter_results.json"
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
