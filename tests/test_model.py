import csv
import json
import unittest
from pathlib import Path

import torch
from sklearn.metrics import f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
LABELS = ["conflict", "negative", "neutral", "positive"]


class ProjectTests(unittest.TestCase):
    def test_aspect_offsets(self):
        path = ROOT / "data/processed/aspect_sentiment_train.csv"
        with path.open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))

        self.assertGreater(len(rows), 0)
        for row in rows:
            start, end = int(row["from"]), int(row["to"])
            self.assertEqual(row["sentence"][start:end], row["aspect"])

    def test_split_has_no_sentence_leakage(self):
        with (ROOT / "data/processed/aspect_sentiment_train.csv").open(
            newline="", encoding="utf-8"
        ) as file:
            rows = list(csv.DictReader(file))
        splits = json.loads(
            (ROOT / "data/processed/splits.json").read_text(encoding="utf-8")
        )

        groups = {}
        for name in ("train", "validation", "test"):
            groups[name] = {
                (rows[i]["domain"], rows[i]["sentence_id"])
                for i in splits[name]
            }

        self.assertTrue(groups["train"].isdisjoint(groups["validation"]))
        self.assertTrue(groups["train"].isdisjoint(groups["test"]))
        self.assertTrue(groups["validation"].isdisjoint(groups["test"]))

    def test_saved_test_metrics(self):
        with (ROOT / "test_predictions.csv").open(
            newline="", encoding="utf-8"
        ) as file:
            rows = list(csv.DictReader(file))

        actual = [row["polarity"] for row in rows]
        baseline = [row["baseline_prediction"] for row in rows]
        transformer = [row["transformer_prediction"] for row in rows]

        self.assertEqual(len(rows), 906)
        self.assertAlmostEqual(
            f1_score(actual, baseline, labels=LABELS, average="macro"), 0.515,
            delta=0.005,
        )
        self.assertAlmostEqual(
            f1_score(actual, transformer, labels=LABELS, average="macro"), 0.738,
            delta=0.005,
        )

    def test_saved_model_forward_pass(self):
        model_dir = ROOT / "best_model"
        tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_dir, local_files_only=True
        )
        model.eval()

        inputs = tokenizer(
            "battery",
            "The [TARGET] battery [/TARGET] is terrible.",
            return_tensors="pt",
        )
        with torch.inference_mode():
            logits = model(**inputs).logits

        self.assertEqual(tuple(logits.shape), (1, 4))
        self.assertTrue(torch.isfinite(logits).all().item())


if __name__ == "__main__":
    unittest.main()