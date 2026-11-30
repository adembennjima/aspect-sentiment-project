import json
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_PATH = Path("implicit_transformer")


class ImplicitInference:
    """Predict category and sentiment for opinions with no target term."""

    def __init__(self) -> None:
        torch.set_num_threads(4)

        metadata = json.loads(
            (MODEL_PATH / "labels.json").read_text(encoding="utf-8")
        )
        self.classes = metadata["classes"]
        self.threshold = metadata["threshold"]

        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL_PATH, local_files_only=True
        )
        self.model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_PATH, local_files_only=True
        ).eval()

    def predict(self, text: str) -> list[dict]:
        if not text.strip():
            return []

        inputs = self.tokenizer(
            text,
            truncation=True,
            max_length=160,
            return_tensors="pt",
        )

        with torch.inference_mode():
            probabilities = torch.sigmoid(
                self.model(**inputs).logits[0]
            ).tolist()

        results = []
        for label, probability in zip(self.classes, probabilities):
            if probability >= self.threshold:
                category, sentiment = label.split("|", 1)
                results.append({
                    "category": category,
                    "sentiment": sentiment,
                    "score": probability,
                })

        return sorted(results, key=lambda item: item["score"], reverse=True)


if __name__ == "__main__":
    print("Loading local implicit model...")
    predictor = ImplicitInference()
    print("Ready. Press Enter on an empty line to quit.\n")

    while True:
        text = input("Restaurant review: ")
        if not text.strip():
            break

        predictions = predictor.predict(text)
        if predictions:
            for item in predictions:
                print(
                    f"{item['category']} → {item['sentiment'].upper()} "
                    f"({item['score']:.1%})"
                )
        else:
            print("No implicit opinion detected.")
        print()