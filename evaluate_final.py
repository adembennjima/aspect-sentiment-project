import csv
import json

import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.pipeline import make_pipeline
from transformers import AutoModelForSequenceClassification, AutoTokenizer

LABELS = ["conflict", "negative", "neutral", "positive"]

with open("data/aspect_sentiment_train.csv", encoding="utf-8") as file:
    rows = list(csv.DictReader(file))

with open("data/splits.json", encoding="utf-8") as file:
    splits = json.load(file)

train_rows = [rows[i] for i in splits["train"]]
test_rows = [rows[i] for i in splits["test"]]
actual = [row["polarity"] for row in test_rows]

# Baseline: train it again using the same training split.
def baseline_input(row):
    return f"{row['sentence']} [ASPECT] {row['aspect']}"

baseline = make_pipeline(
    TfidfVectorizer(ngram_range=(1, 2), min_df=2),
    LogisticRegression(max_iter=1000, class_weight="balanced"),
)
baseline.fit(
    [baseline_input(row) for row in train_rows],
    [row["polarity"] for row in train_rows],
)
baseline_predictions = baseline.predict(
    [baseline_input(row) for row in test_rows]
)

# Transformer: load the model downloaded from Colab.
def mark_aspect(row):
    text = row["sentence"]
    start, end = int(row["from"]), int(row["to"])
    return (
        text[:start] + " [TARGET] "
        + text[start:end] + " [/TARGET] "
        + text[end:]
    )

tokenizer = AutoTokenizer.from_pretrained(
    "best_model", local_files_only=True
)
model = AutoModelForSequenceClassification.from_pretrained(
    "best_model", local_files_only=True
)
model.eval()

transformer_predictions = []

with torch.inference_mode():
    for start in range(0, len(test_rows), 16):
        batch = test_rows[start:start + 16]
        inputs = tokenizer(
            [row["aspect"] for row in batch],
            [mark_aspect(row) for row in batch],
            truncation=True,
            padding=True,
            max_length=160,
            return_tensors="pt",
        )
        ids = model(**inputs).logits.argmax(dim=1).tolist()
        transformer_predictions.extend(LABELS[i] for i in ids)

for name, predictions in [
    ("BASELINE", baseline_predictions),
    ("TRANSFORMER", transformer_predictions),
]:
    print(f"\n{name} — FINAL TEST")
    print(classification_report(
        actual, predictions, labels=LABELS, zero_division=0
    ))

    for domain in ("laptop", "restaurant"):
        indices = [
            i for i, row in enumerate(test_rows)
            if row["domain"] == domain
        ]
        print(f"{name} — {domain}")
        print(classification_report(
            [actual[i] for i in indices],
            [predictions[i] for i in indices],
            labels=LABELS,
            zero_division=0,
        ))

with open("test_predictions.csv", "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=list(test_rows[0].keys())
        + ["baseline_prediction", "transformer_prediction"],
    )
    writer.writeheader()

    for row, base_pred, transformer_pred in zip(
        test_rows, baseline_predictions, transformer_predictions
    ):
        writer.writerow({
            **row,
            "baseline_prediction": base_pred,
            "transformer_prediction": transformer_pred,
        })

print("\nSaved test_predictions.csv")