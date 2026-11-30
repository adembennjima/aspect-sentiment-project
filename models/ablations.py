import csv
import gc
import json
import random

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_NAME = "FacebookAI/roberta-base"
LABELS = ["conflict", "negative", "neutral", "positive"]
LABEL_TO_ID = {label: index for index, label in enumerate(LABELS)}
MODES = ("no_markers", "no_aspect_prefix", "sentence_only")
EPOCHS = 4

if not torch.cuda.is_available():
    raise RuntimeError("Select a GPU runtime in Colab.")

device = torch.device("cuda")

with open("data/aspect_sentiment_train.csv", encoding="utf-8") as file:
    rows = list(csv.DictReader(file))

with open("data/splits.json", encoding="utf-8") as file:
    splits = json.load(file)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


def marked_sentence(row: dict) -> str:
    text = row["sentence"]
    start, end = int(row["from"]), int(row["to"])
    return (
        text[:start]
        + " [TARGET] "
        + text[start:end]
        + " [/TARGET] "
        + text[end:]
    )


def inputs_for(row: dict, mode: str) -> tuple[str, str | None]:
    if mode == "no_markers":
        return row["aspect"], row["sentence"]
    if mode == "no_aspect_prefix":
        return marked_sentence(row), None
    if mode == "sentence_only":
        return row["sentence"], None
    raise ValueError(mode)


class SentimentDataset(Dataset):
    def __init__(self, indices: list[int], mode: str) -> None:
        selected = [rows[index] for index in indices]
        pairs = [inputs_for(row, mode) for row in selected]

        first = [item[0] for item in pairs]
        second = [item[1] for item in pairs]

        if mode == "no_markers":
            self.encoded = tokenizer(
                first,
                second,
                truncation=True,
                padding="max_length",
                max_length=160,
                return_tensors="pt",
            )
        else:
            self.encoded = tokenizer(
                first,
                truncation=True,
                padding="max_length",
                max_length=160,
                return_tensors="pt",
            )

        self.labels = torch.tensor(
            [LABEL_TO_ID[row["polarity"]] for row in selected],
            dtype=torch.long,
        )

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> dict:
        item = {
            key: value[index]
            for key, value in self.encoded.items()
        }
        item["labels"] = self.labels[index]
        return item


def run_mode(mode: str) -> dict:
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    train_data = SentimentDataset(splits["train"], mode)
    validation_data = SentimentDataset(splits["validation"], mode)

    generator = torch.Generator().manual_seed(42)
    train_loader = DataLoader(
        train_data,
        batch_size=8,
        shuffle=True,
        generator=generator,
    )
    validation_loader = DataLoader(validation_data, batch_size=16)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABELS),
        id2label={index: label for index, label in enumerate(LABELS)},
        label2id=LABEL_TO_ID,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)

    history = []
    best_f1 = -1.0
    best_epoch = 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0

        for batch in train_loader:
            batch = {
                key: value.to(device)
                for key, value in batch.items()
            }
            optimizer.zero_grad()
            loss = model(**batch).loss

            if not torch.isfinite(loss):
                raise RuntimeError(f"Invalid loss: {mode}, epoch {epoch}")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        model.eval()
        gold, predicted = [], []

        with torch.inference_mode():
            for batch in validation_loader:
                labels = batch["labels"]
                inputs = {
                    key: value.to(device)
                    for key, value in batch.items()
                    if key != "labels"
                }
                predictions = model(**inputs).logits.argmax(dim=-1).cpu()
                gold.extend(labels.tolist())
                predicted.extend(predictions.tolist())

        f1 = f1_score(
            gold,
            predicted,
            labels=range(len(LABELS)),
            average="macro",
            zero_division=0,
        )
        loss_value = total_loss / len(train_loader)
        history.append({
            "epoch": epoch,
            "training_loss": loss_value,
            "validation_macro_f1": f1,
        })

        print(
            f"{mode}, epoch {epoch}: "
            f"loss={loss_value:.3f}, validation macro F1={f1:.3f}",
            flush=True,
        )

        if f1 > best_f1:
            best_f1 = f1
            best_epoch = epoch

    del model, optimizer, train_loader, validation_loader
    del train_data, validation_data
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "best_epoch": best_epoch,
        "best_validation_macro_f1": best_f1,
        "history": history,
    }


def main() -> None:
    print(f"Device: {device}", flush=True)
    results = {}

    for mode in MODES:
        print(f"\nStarting {mode}", flush=True)
        results[mode] = run_mode(mode)

        with open("ablation_results.json", "w", encoding="utf-8") as file:
            json.dump(results, file, indent=2)

    print("\nBEST VALIDATION RESULTS")
    for mode, result in results.items():
        print(
            f"{mode}: {result['best_validation_macro_f1']:.3f} "
            f"(epoch {result['best_epoch']})"
        )
    print("Saved ablation_results.json", flush=True)


if __name__ == "__main__":
    main()