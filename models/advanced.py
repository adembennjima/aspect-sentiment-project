import json
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForTokenClassification, AutoTokenizer

MODEL_NAME = "FacebookAI/roberta-base"
DATA = Path("data/processed")
OUTPUT = Path("aspect_extractor")
LABELS = {"O": 0, "B-ASP": 1, "I-ASP": 2}
MAX_LENGTH = 160
BATCH_SIZE = 8
EPOCHS = 4


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


class AspectDataset(Dataset):
    def __init__(self, records: list[dict], tokenizer) -> None:
        self.records = records
        self.encodings = tokenizer(
            [record["text"] for record in records],
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
            return_offsets_mapping=True,
        )

        self.labels = []
        for index, record in enumerate(records):
            offsets = self.encodings["offset_mapping"][index]
            labels = [
                -100 if start == end else LABELS["O"]
                for start, end in offsets
            ]

            for term in record["terms"]:
                first = True
                for position, (start, end) in enumerate(offsets):
                    if start == end or end <= term["start"] or start >= term["end"]:
                        continue
                    labels[position] = LABELS["B-ASP" if first else "I-ASP"]
                    first = False

            self.labels.append(labels)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        return {
            "input_ids": torch.tensor(self.encodings["input_ids"][index]),
            "attention_mask": torch.tensor(self.encodings["attention_mask"][index]),
            "labels": torch.tensor(self.labels[index]),
            "offsets": torch.tensor(self.encodings["offset_mapping"][index]),
        }


def predicted_spans(label_ids: list[int], offsets: list[list[int]]) -> set[tuple[int, int]]:
    spans = set()
    current = None

    for label, (start, end) in zip(label_ids, offsets):
        if start == end:
            continue

        if label == LABELS["B-ASP"]:
            if current is not None:
                spans.add(tuple(current))
            current = [start, end]
        elif label == LABELS["I-ASP"]:
            if current is None:
                current = [start, end]
            else:
                current[1] = end
        else:
            if current is not None:
                spans.add(tuple(current))
                current = None

    if current is not None:
        spans.add(tuple(current))

    return spans


def evaluate(model, loader: DataLoader, records: list[dict], device: str) -> tuple[float, float, float]:
    model.eval()
    correct = predicted_total = gold_total = 0
    record_index = 0

    with torch.no_grad():
        for batch in loader:
            logits = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            ).logits

            predictions = logits.argmax(dim=-1).cpu().tolist()
            offsets = batch["offsets"].tolist()

            for labels, token_offsets in zip(predictions, offsets):
                record = records[record_index]
                predicted = predicted_spans(labels, token_offsets)
                gold = {
                    (term["start"], term["end"])
                    for term in record["terms"]
                }

                correct += len(predicted & gold)
                predicted_total += len(predicted)
                gold_total += len(gold)
                record_index += 1

    precision = correct / predicted_total if predicted_total else 0.0
    recall = correct / gold_total if gold_total else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def main() -> None:
    random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}", flush=True)

    train_records = load_jsonl(DATA / "extraction_2014_train.jsonl")
    validation_records = load_jsonl(DATA / "extraction_2014_validation.jsonl")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    train_data = AspectDataset(train_records, tokenizer)
    validation_data = AspectDataset(validation_records, tokenizer)

    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
    validation_loader = DataLoader(validation_data, batch_size=BATCH_SIZE)

    model = AutoModelForTokenClassification.from_pretrained(
        MODEL_NAME,
        num_labels=3,
        id2label={index: name for name, index in LABELS.items()},
        label2id=LABELS,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    best_f1 = -1.0
    history = []

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0

        for step, batch in enumerate(train_loader, start=1):
            optimizer.zero_grad()

            loss = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                labels=batch["labels"].to(device),
            ).loss

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {epoch}, batch {step}")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

            if step % 100 == 0:
                print(f"Epoch {epoch}: {step}/{len(train_loader)} batches", flush=True)

        precision, recall, f1 = evaluate(
            model, validation_loader, validation_records, device
        )
        average_loss = total_loss / len(train_loader)
        history.append({
            "epoch": epoch,
            "train_loss": average_loss,
            "validation_precision": precision,
            "validation_recall": recall,
            "validation_f1": f1,
        })

        print(
            f"Epoch {epoch}: loss={average_loss:.3f}, "
            f"precision={precision:.3f}, recall={recall:.3f}, F1={f1:.3f}",
            flush=True,
        )

        if f1 > best_f1:
            best_f1 = f1
            OUTPUT.mkdir(exist_ok=True)
            model.save_pretrained(OUTPUT)
            tokenizer.save_pretrained(OUTPUT)
            print("Saved new best extractor.", flush=True)

    Path("extraction_history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    print(f"Best validation exact-span F1: {best_f1:.3f}")


if __name__ == "__main__":
    main()