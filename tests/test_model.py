import csv
import json
import unittest
from pathlib import Path

import torch
from sklearn.metrics import f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    RobertaConfig,
)


ROOT = Path(__file__).resolve().parents[1]
LABELS = ["conflict", "negative", "neutral", "positive"]


class ProjectTests(unittest.TestCase):
    """Check saved data and lightweight forward passes for the project."""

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

    def test_small_model_forward_pass_without_checkpoint(self):
        """Exercise the four-label model interface on a fresh Git clone."""
        config = RobertaConfig(
            vocab_size=100, hidden_size=32, intermediate_size=64,
            num_hidden_layers=1, num_attention_heads=4, num_labels=4,
        )
        model = AutoModelForSequenceClassification.from_config(config).eval()
        with torch.inference_mode():
            logits = model(input_ids=torch.tensor([[0, 5, 7, 2]])).logits
        self.assertEqual(tuple(logits.shape), (1, 4))
        self.assertTrue(torch.isfinite(logits).all().item())

    @unittest.skipUnless(
        (ROOT / "best_model/model.safetensors").is_file(),
        "optional trained checkpoint is not included in the Git repository",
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
