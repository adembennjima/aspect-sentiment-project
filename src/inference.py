import time

import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    AutoTokenizer,
)

from models.advanced import predicted_spans

LABELS = ["conflict", "negative", "neutral", "positive"]


class ABSAInference:
    """Extract explicit aspects and classify sentiment for each one."""

    def __init__(self) -> None:
        torch.set_num_threads(4)

        self.extractor_tokenizer = AutoTokenizer.from_pretrained(
            "aspect_extractor", local_files_only=True
        )
        self.extractor = AutoModelForTokenClassification.from_pretrained(
            "aspect_extractor", local_files_only=True
        ).eval()

        self.sentiment_tokenizer = AutoTokenizer.from_pretrained(
            "best_model", local_files_only=True
        )
        self.sentiment_model = AutoModelForSequenceClassification.from_pretrained(
            "best_model", local_files_only=True
        ).eval()

    def predict(self, sentence: str) -> dict:
        sentence = sentence.strip()
        if not sentence:
            raise ValueError("Enter a review before running the model.")

        started = time.perf_counter()

        encoded = self.extractor_tokenizer(
            sentence,
            truncation=True,
            max_length=160,
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        offsets = encoded.pop("offset_mapping")[0].tolist()

        with torch.inference_mode():
            logits = self.extractor(**encoded).logits[0]

        label_ids = logits.argmax(dim=-1).tolist()
        spans = sorted(predicted_spans(label_ids, offsets))

        aspects = []
        marked_sentences = []

        for start, end in spans:
            aspect = sentence[start:end]
            if not aspect.strip():
                continue

            marked = (
                sentence[:start]
                + " [TARGET] "
                + aspect
                + " [/TARGET] "
                + sentence[end:]
            )
            aspects.append({"aspect": aspect, "start": start, "end": end})
            marked_sentences.append(marked)

        if aspects:
            inputs = self.sentiment_tokenizer(
                [item["aspect"] for item in aspects],
                marked_sentences,
                truncation=True,
                max_length=160,
                padding=True,
                return_tensors="pt",
            )

            with torch.inference_mode():
                probabilities = torch.softmax(
                    self.sentiment_model(**inputs).logits, dim=-1
                ).tolist()

            for item, scores in zip(aspects, probabilities):
                item["sentiment"] = LABELS[max(range(len(scores)), key=scores.__getitem__)]
                item["scores"] = dict(zip(LABELS, scores))

        return {
            "sentence": sentence,
            "aspects": aspects,
            "inference_ms": round((time.perf_counter() - started) * 1000, 1),
        }


if __name__ == "__main__":
    print("Loading both local models...")
    predictor = ABSAInference()
    print("Ready. Press Enter on an empty line to quit.\n")

    while True:
        sentence = input("Review: ")
        if not sentence.strip():
            break

        result = predictor.predict(sentence)
        if not result["aspects"]:
            print("No explicit aspects detected.\n")
            continue

        for item in result["aspects"]:
            print(
                f"{item['aspect']} → {item['sentiment'].upper()} "
                f"({item['scores'][item['sentiment']]:.1%})"
            )
        print(f"Inference: {result['inference_ms']} ms\n")