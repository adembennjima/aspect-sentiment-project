import json
import re
from pathlib import Path

DATA = Path("data/processed")


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def main() -> None:
    train = load_jsonl(DATA / "extraction_2014_train.jsonl")
    validation = load_jsonl(DATA / "extraction_2014_validation.jsonl")

    vocabulary = {
        term["term"]
        for sentence in train
        for term in sentence["terms"]
        if term["term"]
    }

    # Longer terms first, so "battery life" wins over "battery".
    alternatives = "|".join(
        re.escape(term) for term in sorted(vocabulary, key=len, reverse=True)
    )
    pattern = re.compile(
        rf"(?<!\w)(?:{alternatives})(?!\w)",
        flags=re.IGNORECASE,
    )

    correct = 0
    predicted_total = 0
    gold_total = 0

    for sentence in validation:
        predicted = {
            (match.start(), match.end())
            for match in pattern.finditer(sentence["text"])
        }
        gold = {
            (term["start"], term["end"])
            for term in sentence["terms"]
        }

        correct += len(predicted & gold)
        predicted_total += len(predicted)
        gold_total += len(gold)

    precision = correct / predicted_total if predicted_total else 0.0
    recall = correct / gold_total if gold_total else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    print(f"Vocabulary: {len(vocabulary)} aspect terms")
    print(f"Validation sentences: {len(validation)}")
    print(f"Exact-span precision: {precision:.3f}")
    print(f"Exact-span recall:    {recall:.3f}")
    print(f"Exact-span F1:        {f1:.3f}")


if __name__ == "__main__":
    main()