import json
from pathlib import Path

import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    AutoTokenizer,
)

from models.advanced import predicted_spans

DATA = Path("data/processed")
LABELS = ["conflict", "negative", "neutral", "positive"]


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def batches(items: list, size: int):
    for start in range(0, len(items), size):
        yield start, items[start:start + size]


def evaluate_domain(
    records: list[dict],
    extractor_tokenizer,
    extractor,
    sentiment_tokenizer,
    sentiment_model,
) -> dict:
    predictions = [set() for _ in records]
    detected = []

    # Extract aspect spans in batches.
    with torch.inference_mode():
        for batch_start, group in batches(records, 8):
            encoded = extractor_tokenizer(
                [record["text"] for record in group],
                padding=True,
                truncation=True,
                max_length=160,
                return_offsets_mapping=True,
                return_tensors="pt",
            )
            offsets = encoded.pop("offset_mapping").tolist()
            labels = extractor(**encoded).logits.argmax(dim=-1).tolist()

            for position, (label_ids, token_offsets) in enumerate(
                zip(labels, offsets)
            ):
                record_index = batch_start + position
                sentence = group[position]["text"]

                for span_start, span_end in predicted_spans(
                    label_ids, token_offsets
                ):
                    aspect = sentence[span_start:span_end]
                    if aspect.strip():
                        detected.append(
                            (record_index, span_start, span_end, aspect)
                        )

    # Classify sentiment for every detected span in batches.
    with torch.inference_mode():
        for _, group in batches(detected, 16):
            aspects = [item[3] for item in group]
            marked = []

            for record_index, span_start, span_end, aspect in group:
                sentence = records[record_index]["text"]
                marked.append(
                    sentence[:span_start]
                    + " [TARGET] "
                    + aspect
                    + " [/TARGET] "
                    + sentence[span_end:]
                )

            encoded = sentiment_tokenizer(
                aspects,
                marked,
                padding=True,
                truncation=True,
                max_length=160,
                return_tensors="pt",
            )
            label_ids = sentiment_model(**encoded).logits.argmax(
                dim=-1
            ).tolist()

            for item, label_id in zip(group, label_ids):
                record_index, span_start, span_end, _ = item
                predictions[record_index].add(
                    (span_start, span_end, LABELS[label_id])
                )

    correct = predicted_total = gold_total = exact_sentences = 0

    for record, predicted in zip(records, predictions):
        gold = {
            (term["start"], term["end"], term["polarity"])
            for term in record["terms"]
        }
        correct += len(predicted & gold)
        predicted_total += len(predicted)
        gold_total += len(gold)
        exact_sentences += predicted == gold

    precision = correct / predicted_total if predicted_total else 0.0
    recall = correct / gold_total if gold_total else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    return {
        "sentences": len(records),
        "gold_aspect_sentiments": gold_total,
        "predicted_aspect_sentiments": predicted_total,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "exact_sentence_accuracy": exact_sentences / len(records),
    }


def main() -> None:
    torch.set_num_threads(4)

    extractor_tokenizer = AutoTokenizer.from_pretrained(
        "aspect_extractor", local_files_only=True
    )
    extractor = AutoModelForTokenClassification.from_pretrained(
        "aspect_extractor", local_files_only=True
    ).eval()

    sentiment_tokenizer = AutoTokenizer.from_pretrained(
        "best_model", local_files_only=True
    )
    sentiment_model = AutoModelForSequenceClassification.from_pretrained(
        "best_model", local_files_only=True
    ).eval()

    results = {}

    for domain in ("laptop", "restaurant"):
        records = load_jsonl(
            DATA / f"semeval2014_{domain}_test.jsonl"
        )
        result = evaluate_domain(
            records,
            extractor_tokenizer,
            extractor,
            sentiment_tokenizer,
            sentiment_model,
        )
        results[domain] = result

        print(f"\n{domain.upper()} — complete pipeline")
        print(
            f"Precision={result['precision']:.3f}, "
            f"Recall={result['recall']:.3f}, "
            f"F1={result['f1']:.3f}"
        )
        print(
            f"Exact sentence accuracy="
            f"{result['exact_sentence_accuracy']:.3f}"
        )

    Path("pipeline_official_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    print("\nSaved pipeline_official_results.json")


if __name__ == "__main__":
    main()