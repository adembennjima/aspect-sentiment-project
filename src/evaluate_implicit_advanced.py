import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from models.implicit_advanced import ReviewDataset, labels_for, load_jsonl, score

MODEL_PATH = Path("implicit_transformer")
TEST_PATH = Path("data/processed/semeval2016_restaurant_test.jsonl")


def main() -> None:
    torch.set_num_threads(4)

    metadata = json.loads(
        (MODEL_PATH / "labels.json").read_text(encoding="utf-8")
    )
    classes = metadata["classes"]
    threshold = metadata["threshold"]

    records = load_jsonl(TEST_PATH)
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH, local_files_only=True
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_PATH, local_files_only=True
    ).eval()

    loader = DataLoader(
        ReviewDataset(records, tokenizer, classes),
        batch_size=8,
    )

    predictions = []
    with torch.inference_mode():
        for batch in loader:
            probabilities = torch.sigmoid(
                model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                ).logits
            ).tolist()

            for row in probabilities:
                predictions.append({
                    label
                    for label, probability in zip(classes, row)
                    if probability >= threshold
                })

    gold = [labels_for(record) for record in records]
    precision, recall, f1 = score(gold, predictions)

    result = {
        "test_sentences": len(records),
        "gold_implicit_opinions": sum(map(len, gold)),
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "unseen_test_labels": sorted(set().union(*gold) - set(classes)),
    }

    Path("implicit_transformer_official_results.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )

    print(f"Test sentences: {len(records)}")
    print(f"Gold NULL-target opinions: {sum(map(len, gold))}")
    print(f"Threshold: {threshold:.2f}")
    print(
        f"Implicit RoBERTa: precision={precision:.3f}, "
        f"recall={recall:.3f}, F1={f1:.3f}"
    )
    print("Saved implicit_transformer_official_results.json")


if __name__ == "__main__":
    main()