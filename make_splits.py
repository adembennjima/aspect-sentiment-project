import csv
import json
from collections import Counter
from sklearn.model_selection import GroupShuffleSplit

with open("data/aspect_sentiment_train.csv", encoding="utf-8") as file:
    rows = list(csv.DictReader(file))

groups = [f"{row['domain']}_{row['sentence_id']}" for row in rows]
all_indices = list(range(len(rows)))

# Reserve the final test set first.
train_val, test = next(
    GroupShuffleSplit(test_size=0.15, random_state=42)
    .split(all_indices, groups=groups)
)

# Split the remaining data into training and validation.
remaining_groups = [groups[i] for i in train_val]
train_relative, val_relative = next(
    GroupShuffleSplit(test_size=0.1765, random_state=43)
    .split(train_val, groups=remaining_groups)
)

splits = {
    "train": [int(train_val[i]) for i in train_relative],
    "validation": [int(train_val[i]) for i in val_relative],
    "test": [int(i) for i in test],
}

with open("data/splits.json", "w", encoding="utf-8") as file:
    json.dump(splits, file, indent=2)

for name, indices in splits.items():
    labels = Counter(rows[i]["polarity"] for i in indices)
    print(f"{name}: {len(indices)} examples | {dict(labels)}")

group_sets = {
    name: {groups[i] for i in indices}
    for name, indices in splits.items()
}
assert group_sets["train"].isdisjoint(group_sets["validation"])
assert group_sets["train"].isdisjoint(group_sets["test"])
assert group_sets["validation"].isdisjoint(group_sets["test"])
print("Check passed: no sentence appears in multiple splits.")