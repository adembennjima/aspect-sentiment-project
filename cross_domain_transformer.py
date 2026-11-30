import csv
import json
import random

import numpy as np
import torch
from sklearn.metrics import classification_report, f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_NAME = "FacebookAI/roberta-base"
LABELS = ["conflict", "negative", "neutral", "positive"]
LABEL_TO_ID = {label: i for i, label in enumerate(LABELS)}

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

if not torch.cuda.is_available():
    raise RuntimeError("Select a GPU runtime in Colab.")

device = torch.device("cuda")

with open("data/aspect_sentiment_train.csv", encoding="utf-8") as file:
    rows = list(csv.DictReader(file))

with open("data/splits.json", encoding="utf-8") as file:
    splits = json.load(file)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def mark_aspect(row):
    text = row["sentence"]
    start, end = int(row["from"]), int(row["to"])
    return (
        text[:start] + " [TARGET] "
        + text[start:end] + " [/TARGET] "
        + text[end:]
    )

class AspectDataset(Dataset):
    def __init__(self, indices):
        selected = [rows[i] for i in indices]
        self.encodings = tokenizer(
            [row["aspect"] for row in selected],
            [mark_aspect(row) for row in selected],
            truncation=True,
            padding="max_length",
            max_length=160,
            return_tensors="pt",
        )
        self.labels = torch.tensor(
            [LABEL_TO_ID[row["polarity"]] for row in selected]
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        item = {
            key: value[index]
            for key, value in self.encodings.items()
        }
        item["labels"] = self.labels[index]
        return item

def predict(model, loader):
    model.eval()
    actual, predicted = [], []

    with torch.inference_mode():
        for batch in loader:
            labels = batch.pop("labels")
            inputs = {
                key: value.to(device)
                for key, value in batch.items()
            }
            predictions = model(**inputs).logits.argmax(dim=1).cpu()
            actual.extend(labels.tolist())
            predicted.extend(predictions.tolist())

    return actual, predicted

results = {}

for source, target in [
    ("laptop", "restaurant"),
    ("restaurant", "laptop"),
]:
    print(f"\nTRAIN: {source} → TEST: {target}", flush=True)

    train_indices = [
        i for i in splits["train"] if rows[i]["domain"] == source
    ]
    val_indices = [
        i for i in splits["validation"] if rows[i]["domain"] == source
    ]
    test_indices = [
        i for i in splits["test"] if rows[i]["domain"] == target
    ]

    train_loader = DataLoader(
        AspectDataset(train_indices), batch_size=8, shuffle=True
    )
    val_loader = DataLoader(
        AspectDataset(val_indices), batch_size=16
    )
    test_loader = DataLoader(
        AspectDataset(test_indices), batch_size=16
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABELS),
        id2label={i: label for i, label in enumerate(LABELS)},
        label2id=LABEL_TO_ID,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    best_f1 = -1.0
    best_weights = None
    best_epoch = None

    for epoch in range(1, 4):
        model.train()
        total_loss = 0.0

        for batch in train_loader:
            batch = {
                key: value.to(device)
                for key, value in batch.items()
            }
            optimizer.zero_grad()
            output = model(**batch)

            if not torch.isfinite(output.loss):
                raise FloatingPointError(
                    f"Invalid loss: {source}, epoch {epoch}"
                )

            output.loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
            total_loss += output.loss.item()

        actual, predicted = predict(model, val_loader)
        val_f1 = f1_score(
            actual, predicted,
            labels=range(len(LABELS)),
            average="macro",
            zero_division=0,
        )

        print(
            f"Epoch {epoch}: loss={total_loss / len(train_loader):.3f}, "
            f"source validation macro F1={val_f1:.3f}",
            flush=True,
        )

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_epoch = epoch
            best_weights = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

    model.load_state_dict(best_weights)
    actual, predicted = predict(model, test_loader)

    report = classification_report(
        actual,
        predicted,
        labels=range(len(LABELS)),
        target_names=LABELS,
        zero_division=0,
        output_dict=True,
    )

    results[f"{source}_to_{target}"] = {
        "best_epoch": best_epoch,
        "source_validation_macro_f1": best_f1,
        "target_test_report": report,
    }

    print(f"\nBest source validation epoch: {best_epoch}")
    print(classification_report(
        actual,
        predicted,
        labels=range(len(LABELS)),
        target_names=LABELS,
        zero_division=0,
    ), flush=True)

    del model, optimizer, best_weights
    torch.cuda.empty_cache()

with open("cross_domain_results.json", "w", encoding="utf-8") as file:
    json.dump(results, file, indent=2)

print("Saved cross_domain_results.json")