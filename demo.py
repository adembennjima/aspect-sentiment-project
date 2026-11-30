import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

LABELS = ["conflict", "negative", "neutral", "positive"]

print("Loading local model...")
tokenizer = AutoTokenizer.from_pretrained(
    "best_model", local_files_only=True
)
model = AutoModelForSequenceClassification.from_pretrained(
    "best_model", local_files_only=True
)
model.eval()
print("Ready. Press Enter on an empty sentence to quit.\n")

while True:
    sentence = input("Sentence: ").strip()
    if not sentence:
        break

    aspects = input("Aspect(s), separated by commas: ").strip()
    if not aspects:
        print("Enter at least one aspect.\n")
        continue

    for aspect in [item.strip() for item in aspects.split(",")]:
        if not aspect:
            continue

        start = sentence.lower().find(aspect.lower())
        if start == -1:
            print(f"\n{aspect}: not found in the sentence.")
            continue

        end = start + len(aspect)
        marked_sentence = (
            sentence[:start]
            + " [TARGET] "
            + sentence[start:end]
            + " [/TARGET] "
            + sentence[end:]
        )

        inputs = tokenizer(
            aspect,
            marked_sentence,
            truncation=True,
            max_length=160,
            return_tensors="pt",
        )

        with torch.inference_mode():
            scores = torch.softmax(model(**inputs).logits[0], dim=0)

        best = scores.argmax().item()
        print(f"\n{aspect} → {LABELS[best].upper()}")
        print(
            "Model scores: "
            + " | ".join(
                f"{label}: {score:.1%}"
                for label, score in zip(LABELS, scores.tolist())
            )
        )

    print()