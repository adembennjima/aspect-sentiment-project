import csv
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline

with open("data/aspect_sentiment_train.csv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

X = [f"{r['sentence']} [ASPECT] {r['aspect']}" for r in rows]
y = [r["polarity"] for r in rows]
groups = [f"{r['domain']}_{r['sentence_id']}" for r in rows]

train, test = next(GroupShuffleSplit(
    test_size=0.2, random_state=42
).split(X, y, groups))

model = make_pipeline(
    TfidfVectorizer(ngram_range=(1, 2), min_df=2),
    LogisticRegression(max_iter=1000, class_weight="balanced"),
)
model.fit([X[i] for i in train], [y[i] for i in train])

predictions = model.predict([X[i] for i in test])
print(classification_report(
    [y[i] for i in test], predictions, zero_division=0
))