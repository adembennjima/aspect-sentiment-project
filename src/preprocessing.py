"""Convert SemEval 2014 XML files into sentence-level JSONL files."""

import json
import xml.etree.ElementTree as ET
from pathlib import Path

RAW = Path("data/raw/semeval2014")
PROCESSED = Path("data/processed")

DATASETS = {
    ("laptop", "train"): "Laptop_Train_v2.xml",
    ("laptop", "test"): "Laptops_Test_Gold.xml",
    ("restaurant", "train"): "Restaurants_Train_v2.xml",
    ("restaurant", "test"): "Restaurants_Test_Gold.xml",
}


def convert_file(domain: str, split: str, filename: str) -> None:
    """Preserve every sentence, including those with no aspect terms."""
    root = ET.parse(RAW / filename).getroot()
    output = PROCESSED / f"semeval2014_{domain}_{split}.jsonl"

    sentence_count = 0
    term_count = 0
    empty_count = 0

    with output.open("w", encoding="utf-8") as file:
        for sentence in root.findall("sentence"):
            text = sentence.findtext("text", default="")
            terms = []

            for aspect in sentence.findall("./aspectTerms/aspectTerm"):
                start = int(aspect.get("from"))
                end = int(aspect.get("to"))
                term = aspect.get("term")

                if text[start:end] != term:
                    raise ValueError(
                        f"{filename}, sentence {sentence.get('id')}: "
                        f"offsets give {text[start:end]!r}, expected {term!r}"
                    )

                terms.append({
                    "start": start,
                    "end": end,
                    "term": term,
                    "polarity": aspect.get("polarity"),
                })

            categories = [
                {
                    "category": aspect.get("category"),
                    "polarity": aspect.get("polarity"),
                }
                for aspect in sentence.findall(
                    "./aspectCategories/aspectCategory"
                )
            ]

            record = {
                "id": sentence.get("id"),
                "domain": domain,
                "split": split,
                "text": text,
                "terms": terms,
                "categories": categories,
            }
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

            sentence_count += 1
            term_count += len(terms)
            empty_count += not terms

    print(
        f"{output}: {sentence_count} sentences, "
        f"{term_count} terms, {empty_count} without terms"
    )


if __name__ == "__main__":
    PROCESSED.mkdir(parents=True, exist_ok=True)

    for (domain, split), filename in DATASETS.items():
        convert_file(domain, split, filename)