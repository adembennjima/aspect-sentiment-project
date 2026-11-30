import json
import re
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForTokenClassification, AutoTokenizer

from models.advanced import AspectDataset, evaluate, load_jsonl

DATA = Path("data/processed")
MODEL = Path("aspect_extractor")


def lexicon_scores(train: list[dict], test: list[dict]) -> dict:
    vocabulary = {
        term["term"]
        for sentence in train
        for term in sentence["terms"]
        if term["term"]
    }
    alternatives = "|".join(
        re.escape(term) for term in sorted(vocabulary, key=len, reverse=True)
    )
    pattern = re.compile(rf"(?<!\w)(?:{alternatives})(?!\w)", re.IGNORECASE)

    correct = predicted_total = gold_total = 0

    for sentence in test:
        predicted = {
            (match.start(), match.end())
            for match in pattern.finditer(sentence["text"])
        }
        gold = {
            (term["start"], term["end"])
            for term in sentence["terms"]
        }
        correct += len(predicted & gold)
        predicted_total += len(predicted)
        gold_total += len(gold)

    precision = correct / predicted_total if predicted_total else 0.0
    recall = correct / gold_total if gold_total else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def main() -> None:
    torch.set_num_threads(4)
    device = "cpu"

    train = load_jsonl(DATA / "extraction_2014_train.jsonl")
    domains = {
        "laptop": load_jsonl(DATA / "semeval2014_laptop_test.jsonl"),
        "restaurant": load_jsonl(DATA / "semeval2014_restaurant_test.jsonl"),
    }

    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForTokenClassification.from_pretrained(
        MODEL, local_files_only=True
    ).to(device)

    results = {}

    for domain, records in domains.items():
        dataset = AspectDataset(records, tokenizer)
        loader = DataLoader(dataset, batch_size=8)
        precision, recall, f1 = evaluate(model, loader, records, device)

        results[domain] = {
            "sentences": len(records),
            "gold_terms": sum(len(record["terms"]) for record in records),
            "lexicon": lexicon_scores(train, records),
            "roberta": {
                "precision": precision,
                "recall": recall,
                "f1": f1,
            },
        }

        print(f"\n{domain.upper()} — official test")
        print(f"Lexicon F1: {results[domain]['lexicon']['f1']:.3f}")
        print(
            f"RoBERTa: precision={precision:.3f}, "
            f"recall={recall:.3f}, F1={f1:.3f}"
        )

    Path("extraction_official_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    print("\nSaved extraction_official_results.json")


if __name__ == "__main__":
    main()