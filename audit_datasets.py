from collections import Counter
from pathlib import Path
import xml.etree.ElementTree as ET

filenames = [
    "Laptop_Train_v2.xml",
    "Laptops_Test_Gold.xml",
    "Restaurants_Train_v2.xml",
    "Restaurants_Test_Gold.xml",
    "ABSA16_Restaurants_Train_SB1_v2.xml",
    "EN_REST_SB1_TEST.xml.gold",
]

for filename in filenames:
    path = Path("data") / filename
    root = ET.parse(path).getroot()

    sentences = list(root.iter("sentence"))
    terms = list(root.iter("aspectTerm"))
    opinions = list(root.iter("Opinion"))
    null_targets = sum(
        opinion.get("target") == "NULL" for opinion in opinions
    )

    polarities = Counter(
        item.get("polarity") for item in terms + opinions
    )
    missing_text = sum(
        sentence.findtext("text") is None for sentence in sentences
    )

    print(f"\n{filename}")
    print(f"Root: {root.tag}")
    print(f"Sentences: {len(sentences)}")
    print(f"Explicit aspect terms: {len(terms)}")
    print(f"Opinion tuples: {len(opinions)}")
    print(f"NULL targets: {null_targets}")
    print(f"Missing sentence text: {missing_text}")
    print(f"Polarities: {dict(polarities)}")