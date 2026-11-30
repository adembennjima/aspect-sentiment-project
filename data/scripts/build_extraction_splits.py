import csv
import hashlib
import json
from pathlib import Path

DATA = Path("data/processed")
CSV_FILE = DATA / "aspect_sentiment_train.csv"
SPLITS_FILE = DATA / "splits.json"

SOURCE_FILES = [
    DATA / "semeval2014_laptop_train.jsonl",
    DATA / "semeval2014_restaurant_train.jsonl",
]


def fallback_split(domain: str, sentence_id: str) -> str:
    """Assign sentences without aspect terms reproducibly."""
    key = f"{domain}:{sentence_id}".encode("utf-8")
    value = int(hashlib.sha256(key).hexdigest()[:8], 16) / 0xFFFFFFFF

    if value < 0.70:
        return "train"
    if value < 0.85:
        return "validation"
    return "test"


def main() -> None:
    with CSV_FILE.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    with SPLITS_FILE.open(encoding="utf-8") as file:
        splits = json.load(file)

    sentence_splits = {}

    for split, indices in splits.items():
        for index in indices:
            row = rows[index]
            key = (row["domain"], str(row["sentence_id"]))

            previous = sentence_splits.get(key)
            if previous is not None and previous != split:
                raise ValueError(f"Sentence appears in two splits: {key}")

            sentence_splits[key] = split

    records = {"train": [], "validation": [], "test": []}
    found_keys = set()

    for source in SOURCE_FILES:
        with source.open(encoding="utf-8") as file:
            for line in file:
                record = json.loads(line)
                key = (record["domain"], str(record["id"]))

                if key in found_keys:
                    raise ValueError(f"Duplicate sentence: {key}")
                found_keys.add(key)

                split = sentence_splits.get(
                    key, fallback_split(record["domain"], str(record["id"]))
                )
                record["split"] = split
                records[split].append(record)

    missing = set(sentence_splits) - found_keys
    if missing:
        raise ValueError(f"CSV sentences missing from XML: {list(missing)[:5]}")

    for split, items in records.items():
        output = DATA / f"extraction_2014_{split}.jsonl"
        with output.open("w", encoding="utf-8") as file:
            for item in items:
                file.write(json.dumps(item, ensure_ascii=False) + "\n")

        terms = sum(len(item["terms"]) for item in items)
        empty = sum(not item["terms"] for item in items)
        print(f"{split}: {len(items)} sentences, {terms} terms, {empty} without terms")

    print("Check passed: no sentence appears in multiple splits.")


if __name__ == "__main__":
    main()