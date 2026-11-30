import json
import random
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_NAME = "FacebookAI/roberta-base"
DATA = Path("data/processed")
OUTPUT = Path("implicit_transformer")
MAX_LENGTH = 160
BATCH_SIZE = 8
EPOCHS = 4


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def labels_for(record: dict) -> set[str]:
    return {
        f"{opinion['category']}|{opinion['polarity']}"
        for opinion in record["opinions"]
        if opinion["target"] == "NULL"
    }


def score(gold: list[set[str]], predicted: list[set[str]]) -> tuple[float, float, float]:
    correct = sum(len(a & b) for a, b in zip(gold, predicted))
    predicted_count = sum(len(items) for items in predicted)
    gold_count = sum(len(items) for items in gold)

    precision = correct / predicted_count if predicted_count else 0.0
    recall = correct / gold_count if gold_count else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


class ReviewDataset(Dataset):
    def __init__(self, records: list[dict], tokenizer, classes: list[str]) -> None:
        self.encoded = tokenizer(
            [record["text"] for record in records],
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
        )
        self.labels = [
            [float(label in labels_for(record)) for label in classes]
            for record in records
        ]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> dict:
        return {
            "input_ids": torch.tensor(self.encoded["input_ids"][index]),
            "attention_mask": torch.tensor(self.encoded["attention_mask"][index]),
            "labels": torch.tensor(self.labels[index], dtype=torch.float32),
        }


def validation_probabilities(model, loader: DataLoader, device: str) -> torch.Tensor:
    model.eval()
    batches = []

    with torch.inference_mode():
        for batch in loader:
            logits = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            ).logits
            batches.append(torch.sigmoid(logits).cpu())

    return torch.cat(batches)


def main() -> None:
    random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}", flush=True)

    train = load_jsonl(DATA / "implicit_2016_train.jsonl")
    validation = load_jsonl(DATA / "implicit_2016_validation.jsonl")
    classes = sorted(set().union(*(labels_for(record) for record in train)))
    gold_validation = [labels_for(record) for record in validation]

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    train_loader = DataLoader(
        ReviewDataset(train, tokenizer, classes),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    validation_loader = DataLoader(
        ReviewDataset(validation, tokenizer, classes),
        batch_size=BATCH_SIZE,
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(classes),
        problem_type="multi_label_classification",
    ).to(device)

    positives = torch.tensor(
        [sum(label in labels_for(record) for record in train) for label in classes],
        dtype=torch.float32,
        device=device,
    )
    pos_weight = ((len(train) - positives) / positives.clamp(min=1)).clamp(max=20)

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    best_f1 = -1.0
    history = []

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0

        for batch in train_loader:
            optimizer.zero_grad()
            logits = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            ).logits
            loss = F.binary_cross_entropy_with_logits(
                logits,
                batch["labels"].to(device),
                pos_weight=pos_weight,
            )

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss in epoch {epoch}")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        probabilities = validation_probabilities(
            model, validation_loader, device
        ).tolist()

        epoch_best = None
        for threshold in (i / 100 for i in range(10, 91, 5)):
            predicted = [
                {
                    label
                    for label, probability in zip(classes, row)
                    if probability >= threshold
                }
                for row in probabilities
            ]
            precision, recall, f1 = score(gold_validation, predicted)

            if epoch_best is None or f1 > epoch_best["f1"]:
                epoch_best = {
                    "threshold": threshold,
                    "precision": precision,
                    "recall": recall,
                    "f1": f1,
                }

        average_loss = total_loss / len(train_loader)
        history.append({"epoch": epoch, "loss": average_loss, **epoch_best})

        print(
            f"Epoch {epoch}: loss={average_loss:.3f}, "
            f"threshold={epoch_best['threshold']:.2f}, "
            f"P={epoch_best['precision']:.3f}, "
            f"R={epoch_best['recall']:.3f}, "
            f"F1={epoch_best['f1']:.3f}",
            flush=True,
        )

        if epoch_best["f1"] > best_f1:
            best_f1 = epoch_best["f1"]
            OUTPUT.mkdir(exist_ok=True)
            model.save_pretrained(OUTPUT)
            tokenizer.save_pretrained(OUTPUT)
            (OUTPUT / "labels.json").write_text(
                json.dumps(
                    {"classes": classes, "threshold": epoch_best["threshold"]},
                    indent=2,
                ),
                encoding="utf-8",
            )
            print("Saved new best implicit model.", flush=True)

    Path("implicit_training_history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    print(f"Best validation implicit F1: {best_f1:.3f}")


if __name__ == "__main__":
    main()