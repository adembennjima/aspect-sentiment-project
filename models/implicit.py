import json
from collections import Counter
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer

DATA = Path("data/processed")


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def implicit_labels(record: dict) -> set[str]:
    """Return category and polarity pairs with no explicit target."""
    return {
        f"{opinion['category']}|{opinion['polarity']}"
        for opinion in record["opinions"]
        if opinion["target"] == "NULL"
    }


def scores(gold: list[set[str]], predicted: list[set[str]]) -> tuple[float, float, float]:
    correct = sum(len(a & b) for a, b in zip(gold, predicted))
    predicted_total = sum(len(items) for items in predicted)
    gold_total = sum(len(items) for items in gold)

    precision = correct / predicted_total if predicted_total else 0.0
    recall = correct / gold_total if gold_total else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def main() -> None:
    train = load_jsonl(DATA / "implicit_2016_train.jsonl")
    validation = load_jsonl(DATA / "implicit_2016_validation.jsonl")

    train_labels = [implicit_labels(record) for record in train]
    validation_labels = [implicit_labels(record) for record in validation]

    binarizer = MultiLabelBinarizer()
    y_train = binarizer.fit_transform(train_labels)

    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
    )
    x_train = vectorizer.fit_transform(record["text"] for record in train)
    x_validation = vectorizer.transform(
        record["text"] for record in validation
    )

    model = OneVsRestClassifier(
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        )
    )
    model.fit(x_train, y_train)
    probabilities = model.predict_proba(x_validation)

    best = None
    for threshold in (i / 100 for i in range(5, 96, 5)):
        predictions = [
            {
                label
                for label, probability in zip(binarizer.classes_, row)
                if probability >= threshold
            }
            for row in probabilities
        ]
        precision, recall, f1 = scores(validation_labels, predictions)

        if best is None or f1 > best["f1"]:
            best = {
                "threshold": threshold,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }

    counts = Counter(label for labels in train_labels for label in labels)
    most_common = counts.most_common(1)[0][0]
    majority_predictions = [{most_common} for _ in validation]
    majority = scores(validation_labels, majority_predictions)

    unseen = set().union(*validation_labels) - set(binarizer.classes_)

    output = Path("models/implicit_category_sentiment.joblib")
    joblib.dump(
        {
            "vectorizer": vectorizer,
            "model": model,
            "classes": binarizer.classes_,
            "threshold": best["threshold"],
        },
        output,
    )

    print(f"Training labels: {len(binarizer.classes_)}")
    print(f"Validation labels unseen in training: {len(unseen)}")
    print(f"Most-common-label baseline F1: {majority[2]:.3f}")
    print(
        f"Implicit model: threshold={best['threshold']:.2f}, "
        f"precision={best['precision']:.3f}, "
        f"recall={best['recall']:.3f}, F1={best['f1']:.3f}"
    )
    print(f"Saved {output}")


if __name__ == "__main__":
    main()