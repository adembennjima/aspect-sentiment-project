import json
from collections import Counter
from pathlib import Path

import joblib

from models.implicit import implicit_labels, load_jsonl, scores

TEST = Path("data/processed/semeval2016_restaurant_test.jsonl")
TRAIN = Path("data/processed/implicit_2016_train.jsonl")


def main() -> None:
    saved = joblib.load("models/implicit_category_sentiment.joblib")
    test = load_jsonl(TEST)
    train = load_jsonl(TRAIN)

    gold = [implicit_labels(record) for record in test]
    probabilities = saved["model"].predict_proba(
        saved["vectorizer"].transform(record["text"] for record in test)
    )

    predictions = [
        {
            label
            for label, probability in zip(saved["classes"], row)
            if probability >= saved["threshold"]
        }
        for row in probabilities
    ]

    precision, recall, f1 = scores(gold, predictions)

    counts = Counter(
        label
        for record in train
        for label in implicit_labels(record)
    )
    majority_label = counts.most_common(1)[0][0]
    baseline = scores(gold, [{majority_label} for _ in test])

    unseen = set().union(*gold) - set(saved["classes"])
    result = {
        "test_sentences": len(test),
        "gold_implicit_opinions": sum(map(len, gold)),
        "threshold": saved["threshold"],
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "most_common_label_baseline_f1": baseline[2],
        "unseen_test_labels": sorted(unseen),
    }

    Path("implicit_official_results.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )

    print(f"Test sentences: {len(test)}")
    print(f"Gold NULL-target opinions: {sum(map(len, gold))}")
    print(f"Unseen labels: {len(unseen)}")
    print(f"Most-common-label baseline F1: {baseline[2]:.3f}")
    print(
        f"Implicit model: precision={precision:.3f}, "
        f"recall={recall:.3f}, F1={f1:.3f}"
    )
    print("Saved implicit_official_results.json")


if __name__ == "__main__":
    main()