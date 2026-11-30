import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

LABELS = ["conflict", "negative", "neutral", "positive"]
REPETITIONS = 5000
SEED = 42


def macro_f1(gold, predictions) -> float:
    return f1_score(
        gold,
        predictions,
        labels=LABELS,
        average="macro",
        zero_division=0,
    )


def main() -> None:
    with open("test_predictions.csv", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    gold = np.array([row["polarity"] for row in rows])
    baseline = np.array([row["baseline_prediction"] for row in rows])
    transformer = np.array(
        [row["transformer_prediction"] for row in rows]
    )

    groups = defaultdict(list)
    for index, row in enumerate(rows):
        groups[(row["domain"], row["sentence_id"])].append(index)

    sentence_groups = list(groups.values())
    rng = np.random.default_rng(SEED)
    differences = []

    for _ in range(REPETITIONS):
        sampled_groups = rng.integers(
            0, len(sentence_groups), size=len(sentence_groups)
        )
        indices = [
            index
            for group_number in sampled_groups
            for index in sentence_groups[group_number]
        ]

        difference = (
            macro_f1(gold[indices], transformer[indices])
            - macro_f1(gold[indices], baseline[indices])
        )
        differences.append(difference)

    baseline_f1 = macro_f1(gold, baseline)
    transformer_f1 = macro_f1(gold, transformer)
    lower, upper = np.percentile(differences, [2.5, 97.5])

    result = {
        "method": "paired bootstrap resampling by domain and sentence ID",
        "seed": SEED,
        "repetitions": REPETITIONS,
        "aspect_rows": len(rows),
        "sentence_groups": len(sentence_groups),
        "baseline_macro_f1": baseline_f1,
        "transformer_macro_f1": transformer_f1,
        "difference": transformer_f1 - baseline_f1,
        "difference_95_percent_ci": [float(lower), float(upper)],
    }

    Path("significance_results.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )

    print(f"Aspect rows: {len(rows)}")
    print(f"Sentence groups: {len(sentence_groups)}")
    print(f"Baseline macro F1: {baseline_f1:.3f}")
    print(f"RoBERTa macro F1: {transformer_f1:.3f}")
    print(
        f"Improvement: {transformer_f1 - baseline_f1:.3f} "
        f"(95% bootstrap CI: {lower:.3f} to {upper:.3f})"
    )
    print("Saved significance_results.json")


if __name__ == "__main__":
    main()