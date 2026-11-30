from collections import Counter
from pathlib import Path
import xml.etree.ElementTree as ET

for filename in ("Laptop_Train_v2.xml", "Restaurants_Train_v2.xml"):
    path = Path("data") / filename
    root = ET.parse(path).getroot()
    sentences = root.findall("sentence")
    aspects = root.findall(".//aspectTerm")
    labels = Counter(aspect.get("polarity") for aspect in aspects)

    print(f"\n{filename}")
    print(f"Sentences: {len(sentences)}")
    print(f"Aspects: {len(aspects)}")
    print(f"Sentiment labels: {dict(labels)}")