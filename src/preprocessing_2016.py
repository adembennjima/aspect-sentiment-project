import json
import xml.etree.ElementTree as ET
from pathlib import Path

RAW = Path("data/raw/semeval2016")
PROCESSED = Path("data/processed")

FILES = {
    "train": "ABSA16_Restaurants_Train_SB1_v2.xml",
    "test": "EN_REST_SB1_TEST.xml.gold",
}


def convert(split: str, filename: str) -> None:
    root = ET.parse(RAW / filename).getroot()
    output = PROCESSED / f"semeval2016_restaurant_{split}.jsonl"

    sentence_count = 0
    opinion_count = 0
    null_count = 0

    with output.open("w", encoding="utf-8") as file:
        for review in root.findall("Review"):
            review_id = review.get("rid")

            for sentence in review.findall("./sentences/sentence"):
                text = sentence.findtext("text", default="")
                opinions = []

                for opinion in sentence.findall("./Opinions/Opinion"):
                    target = opinion.get("target", "")
                    start = int(opinion.get("from", "0"))
                    end = int(opinion.get("to", "0"))

                    if target != "NULL" and text[start:end] != target:
                        raise ValueError(
                            f"Offset mismatch in {split}, "
                            f"sentence {sentence.get('id')}: "
                            f"{target!r} != {text[start:end]!r}"
                        )

                    opinions.append({
                        "target": target,
                        "category": opinion.get("category"),
                        "polarity": opinion.get("polarity"),
                        "start": start,
                        "end": end,
                    })
                    opinion_count += 1
                    null_count += target == "NULL"

                record = {
                    "id": sentence.get("id"),
                    "review_id": review_id,
                    "domain": "restaurant",
                    "split": split,
                    "text": text,
                    "opinions": opinions,
                }
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
                sentence_count += 1

    print(
        f"{output}: {sentence_count} sentences, "
        f"{opinion_count} opinions, {null_count} NULL targets"
    )


if __name__ == "__main__":
    PROCESSED.mkdir(parents=True, exist_ok=True)
    for split, filename in FILES.items():
        convert(split, filename)