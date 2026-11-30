import hashlib
import json
from pathlib import Path

DATA = Path("data/processed")
SOURCE = DATA / "semeval2016_restaurant_train.jsonl"


def main() -> None:
    groups = {"train": [], "validation": []}

    with SOURCE.open(encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)
            review_id = record["review_id"]
            if not review_id:
                raise ValueError(f"Missing review ID: {record['id']}")

            digest = hashlib.sha256(review_id.encode("utf-8")).hexdigest()
            fraction = int(digest[:8], 16) / 0xFFFFFFFF
            split = "validation" if fraction < 0.20 else "train"

            record["split"] = split
            groups[split].append(record)

    for split, records in groups.items():
        output = DATA / f"implicit_2016_{split}.jsonl"
        with output.open("w", encoding="utf-8") as file:
            for record in records:
                file.write(json.dumps(record, ensure_ascii=False) + "\n")

        null_opinions = sum(
            opinion["target"] == "NULL"
            for record in records
            for opinion in record["opinions"]
        )
        print(
            f"{split}: {len(records)} sentences, "
            f"{null_opinions} NULL-target opinions"
        )


if __name__ == "__main__":
    main()