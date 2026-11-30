import csv
import xml.etree.ElementTree as ET
from pathlib import Path

DATASETS = {
    "laptop": "Laptop_Train_v2.xml",
    "restaurant": "Restaurants_Train_v2.xml",
}

rows = []

for domain, filename in DATASETS.items():
    root = ET.parse(Path("data") / filename).getroot()

    for sentence in root.findall("sentence"):
        text = sentence.findtext("text", default="")

        for aspect in sentence.findall("./aspectTerms/aspectTerm"):
            rows.append({
                "domain": domain,
                "sentence_id": sentence.get("id"),
                "sentence": text,
                "aspect": aspect.get("term"),
                "polarity": aspect.get("polarity"),
                "from": aspect.get("from"),
                "to": aspect.get("to"),
            })

output = Path("data") / "aspect_sentiment_train.csv"
with output.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print(f"Saved {len(rows)} aspect examples to {output}")
for row in rows[:5]:
    print(row)