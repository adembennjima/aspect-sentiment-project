import csv
import json
import re
from collections import Counter
from pathlib import Path

DATA = Path("data/processed/extraction_2014_test.jsonl")

NEGATION = re.compile(
    r"\b(?:not|never|no|without|hardly|cannot|can't|don't|doesn't|isn't|wasn't)\b",
    re.IGNORECASE,
)
CONTRAST = re.compile(
    r"\b(?:but|however|although|though|yet|whereas|despite)\b",
    re.IGNORECASE,
)


def category(row: dict, aspect_count: int) -> str:
    """Assign one observable category using a fixed priority order."""
    sentence = row["sentence"]
    true = row["polarity"]
    predicted = row["transformer_prediction"]

    if true == "conflict" or predicted == "conflict":
        return "conflict_label"
    if NEGATION.search(sentence):
        return "negation_cue"
    if CONTRAST.search(sentence):
        return "contrast_cue"
    if aspect_count > 1:
        return "multiple_aspects"
    if true == "neutral" or predicted == "neutral":
        return "neutral_boundary"
    return "other_polarity_confusion"


def main() -> None:
    aspect_counts = {}

    with DATA.open(encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)
            key = (record["domain"], str(record["id"]))
            aspect_counts[key] = len(record["terms"])

    with open("error_cases.csv", newline="", encoding="utf-8") as file:
        errors = list(csv.DictReader(file))

    output_rows = []
    for row in errors:
        key = (row["domain"], str(row["sentence_id"]))
        if key not in aspect_counts:
            raise ValueError(f"Sentence missing from internal test: {key}")
        if row["polarity"] == row["transformer_prediction"]:
            raise ValueError(f"Correct prediction in error file: {key}")

        count = aspect_counts[key]
        output_rows.append({
            **row,
            "aspect_count": count,
            "auto_category": category(row, count),
            "reviewed_category": "",
            "review_notes": "",
        })

    with open("error_taxonomy.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=output_rows[0].keys())
        writer.writeheader()
        writer.writerows(output_rows)

    counts = Counter(row["auto_category"] for row in output_rows)
    summary = {
        "total_errors": len(output_rows),
        "by_auto_category": dict(counts.most_common()),
    }
    Path("error_taxonomy_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print(f"Categorized {len(output_rows)} errors:")
    for name, count in counts.most_common():
        print(f"  {name}: {count}")
    print("Saved error_taxonomy.csv and error_taxonomy_summary.json")


if __name__ == "__main__":
    main()