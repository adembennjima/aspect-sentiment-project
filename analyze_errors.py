import csv
from collections import Counter

from sklearn.metrics import confusion_matrix

LABELS = ["conflict", "negative", "neutral", "positive"]

with open("test_predictions.csv", encoding="utf-8") as file:
    rows = list(csv.DictReader(file))

fixed = [
    row for row in rows
    if row["baseline_prediction"] != row["polarity"]
    and row["transformer_prediction"] == row["polarity"]
]
regressed = [
    row for row in rows
    if row["baseline_prediction"] == row["polarity"]
    and row["transformer_prediction"] != row["polarity"]
]
errors = [
    row for row in rows
    if row["transformer_prediction"] != row["polarity"]
]

print(f"Baseline mistakes corrected by RoBERTa: {len(fixed)}")
print(f"New mistakes made by RoBERTa: {len(regressed)}")
print(f"Total RoBERTa mistakes: {len(errors)}")

print("\nMost common confusions (true label → predicted label):")
for pair, count in Counter(
    (row["polarity"], row["transformer_prediction"])
    for row in errors
).most_common():
    print(f"{pair[0]} → {pair[1]}: {count}")

matrix = confusion_matrix(
    [row["polarity"] for row in rows],
    [row["transformer_prediction"] for row in rows],
    labels=LABELS,
)

with open("confusion_matrix.csv", "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["true / predicted", *LABELS])
    for label, values in zip(LABELS, matrix):
        writer.writerow([label, *values])

with open("error_cases.csv", "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(errors)

print("\nExample errors:")
for row in errors[:10]:
    print(
        f"\n[{row['domain']}] Aspect: {row['aspect']}"
        f"\nTrue: {row['polarity']} | Predicted: "
        f"{row['transformer_prediction']}"
        f"\n{row['sentence']}"
    )

print("\nSaved confusion_matrix.csv and error_cases.csv")