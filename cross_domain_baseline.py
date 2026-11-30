import csv
import json

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.pipeline import make_pipeline

with open("data/aspect_sentiment_train.csv", encoding="utf-8") as file:
    rows = list(csv.DictReader(file))

with open("data/splits.json", encoding="utf-8") as file:
    splits = json.load(file)

def model_input(row):
    return f"{row['sentence']} [ASPECT] {row['aspect']}"

for source, target in [
    ("laptop", "restaurant"),
    ("restaurant", "laptop"),
]:
    train = [
        rows[i] for i in splits["train"]
        if rows[i]["domain"] == source
    ]
    test = [
        rows[i] for i in splits["test"]
        if rows[i]["domain"] == target
    ]

    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2),
        LogisticRegression(max_iter=1000, class_weight="balanced"),
    )
    model.fit(
        [model_input(row) for row in train],
        [row["polarity"] for row in train],
    )

    predictions = model.predict([model_input(row) for row in test])
    print(f"\nTrain on {source} → test on {target}")
    print(classification_report(
        [row["polarity"] for row in test],
        predictions,
        labels=["conflict", "negative", "neutral", "positive"],
        zero_division=0,
    ))