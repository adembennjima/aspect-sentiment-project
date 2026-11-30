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
label_to_id = {label: i for i, label in enumerate(LABELS)}

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

if not torch.cuda.is_available():
    raise RuntimeError("No cloud GPU found. Select a GPU runtime in Colab.")

device = torch.device("cuda")
print("Device:", device, flush=True)

with open("data/aspect_sentiment_train.csv", encoding="utf-8") as file:
    rows = list(csv.DictReader(file))

with open("data/splits.json", encoding="utf-8") as file:
    splits = json.load(file)

train_idx = splits["train"]
val_idx = splits["validation"]

def mark_aspect(row):
    text = row["sentence"]
    start = int(row["from"])
    end = int(row["to"])
    return (
        text[:start]
        + " [TARGET] "
        + text[start:end]
        + " [/TARGET] "
        + text[end:]
    )

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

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
            [label_to_id[row["polarity"]] for row in selected],
            dtype=torch.long,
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

train_loader = DataLoader(
    AspectDataset(train_idx),
    batch_size=8,
    shuffle=True,
)
val_loader = DataLoader(
    AspectDataset(val_idx),
    batch_size=16,
)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=len(LABELS),
    id2label={i: label for i, label in enumerate(LABELS)},
    label2id=label_to_id,
).to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
best_f1 = -1.0
history = []

for epoch in range(1, 5):
    model.train()
    total_loss = 0.0

    for step, batch in enumerate(train_loader, start=1):
        batch = {
            key: value.to(device)
            for key, value in batch.items()
        }

        optimizer.zero_grad()
        output = model(**batch)
        if not torch.isfinite(output.loss):
            raise FloatingPointError(
                f"Invalid loss at epoch {epoch}, batch {step}"
            )
        output.loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=True
        )
        optimizer.step()
        total_loss += output.loss.item()

        if step % 100 == 0:
            print(
                f"Epoch {epoch}: trained {step}/{len(train_loader)} batches",
                flush=True,
            )

    model.eval()
    actual = []
    predicted = []

    with torch.no_grad():
        for batch in val_loader:
            labels = batch.pop("labels")
            inputs = {
                key: value.to(device)
                for key, value in batch.items()
            }

            predictions = model(**inputs).logits.argmax(dim=1).cpu()
            actual.extend(labels.tolist())
            predicted.extend(predictions.tolist())

    macro_f1 = f1_score(
        actual,
        predicted,
        labels=range(len(LABELS)),
        average="macro",
        zero_division=0,
    )

    average_loss = total_loss / len(train_loader)
    history.append({
        "epoch": epoch,
        "training_loss": average_loss,
        "validation_macro_f1": macro_f1,
    })

    print(
        f"Epoch {epoch}: loss={average_loss:.3f}, "
        f"validation macro F1={macro_f1:.3f}",
        flush=True,
    )

    if macro_f1 > best_f1:
        best_f1 = macro_f1

        model.save_pretrained("best_model")
        tokenizer.save_pretrained("best_model")

        report = classification_report(
            actual,
            predicted,
            labels=range(len(LABELS)),
            target_names=LABELS,
            zero_division=0,
        )
        print("New best model:\n" + report, flush=True)

    with open("training_history.json", "w", encoding="utf-8") as file:
        json.dump(history, file, indent=2)

print(f"Best validation macro F1: {best_f1:.3f}", flush=True)