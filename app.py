import html
import time
from collections import Counter
from pathlib import Path

import pandas as pd
import streamlit as st

from src.implicit_inference import ImplicitInference
from src.inference import ABSAInference

COLORS = {
    "positive": "#16a34a",
    "negative": "#dc2626",
    "neutral": "#64748b",
    "conflict": "#d97706",
}

EXAMPLES = {
    "Laptop: mixed opinions": "The screen is excellent, but the battery is terrible.",
    "Restaurant: multiple aspects": "The food was delicious, but the service was slow.",
    "Restaurant: implicit opinion": "The experience was wonderful.",
}


@st.cache_resource
def load_explicit_model() -> ABSAInference:
    return ABSAInference()


@st.cache_resource
def load_implicit_model() -> ImplicitInference:
    return ImplicitInference()


def highlight(sentence: str, aspects: list[dict]) -> str:
    parts = []
    position = 0

    for item in sorted(aspects, key=lambda aspect: aspect["start"]):
        start, end = item["start"], item["end"]
        if start < position:
            continue

        parts.append(html.escape(sentence[position:start]))
        color = COLORS[item["sentiment"]]
        parts.append(
            f'<mark style="background:{color};color:white;'
            f'padding:3px 5px;border-radius:4px">'
            f'{html.escape(sentence[start:end])}</mark>'
        )
        position = end

    parts.append(html.escape(sentence[position:]))
    return "".join(parts)


st.set_page_config(page_title="Aspect Sentiment Explorer", layout="wide")
st.title("Aspect Sentiment Explorer")
st.write("Analyze opinions about specific aspects of laptop or restaurant reviews.")

domain = st.radio("Review domain", ["Laptop", "Restaurant"], horizontal=True)
example_name = st.selectbox("Try an example", list(EXAMPLES))
review = st.text_area(
    "Write a review",
    value=EXAMPLES[example_name],
    height=110,
    key=f"review_{example_name}",
)
uploaded = st.file_uploader(
    "Or upload a .txt file with one review per line",
    type=["txt"],
)

if st.button("Analyze", type="primary"):
    if uploaded is not None:
        try:
            lines = uploaded.getvalue().decode("utf-8").splitlines()
        except UnicodeDecodeError:
            st.error("Upload a UTF-8 encoded text file.")
            st.stop()
        reviews = [line.strip() for line in lines if line.strip()]
    else:
        reviews = [review.strip()] if review.strip() else []

    if not reviews:
        st.error("Enter a review or upload a nonempty text file.")
        st.stop()
    if len(reviews) > 50:
        st.error("Upload at most 50 reviews at a time.")
        st.stop()
    if any(len(item) > 2000 for item in reviews):
        st.error("Each review must contain at most 2,000 characters.")
        st.stop()

    with st.spinner("Loading models and analyzing reviews..."):
        explicit_model = load_explicit_model()
        implicit_model = load_implicit_model() if domain == "Restaurant" else None

        started = time.perf_counter()
        results = []
        for item in reviews:
            result = explicit_model.predict(item)
            result["implicit"] = (
                implicit_model.predict(item) if implicit_model else []
            )
            results.append(result)
        average_ms = (time.perf_counter() - started) * 1000 / len(reviews)

    explicit_count = sum(len(item["aspects"]) for item in results)
    implicit_count = sum(len(item["implicit"]) for item in results)
    sentiment_counts = Counter(
        aspect["sentiment"]
        for result in results
        for aspect in result["aspects"] + result["implicit"]
    )

    folders = ["aspect_extractor", "best_model"]
    if implicit_model:
        folders.append("implicit_transformer")
    model_size_mb = sum(
        path.stat().st_size
        for folder in folders
        for path in Path(folder).glob("*.safetensors")
    ) / (1024 * 1024)

    first, second, third, fourth = st.columns(4)
    first.metric("Reviews", len(results))
    second.metric("Explicit aspects", explicit_count)
    third.metric("Implicit opinions", implicit_count)
    fourth.metric("Average inference", f"{average_ms:.0f} ms")
    st.caption(
        f"Local model weights: {model_size_mb:.0f} MB · "
        "Scores are model outputs, not calibrated probabilities."
    )

    if sentiment_counts:
        st.subheader("Sentiment across reviews")
        chart = pd.DataFrame(
            {
                "Sentiment": list(COLORS),
                "Opinions": [sentiment_counts[label] for label in COLORS],
            }
        ).set_index("Sentiment")
        st.bar_chart(chart)

    st.subheader("Review results")
    for number, result in enumerate(results, start=1):
        with st.container(border=True):
            st.write(f"**Review {number}**")
            st.markdown(
                highlight(result["sentence"], result["aspects"]),
                unsafe_allow_html=True,
            )

            if result["aspects"]:
                st.write("**Explicit aspect terms**")
                for aspect in result["aspects"]:
                    st.write(
                        f"{aspect['aspect']} → "
                        f"**{aspect['sentiment'].upper()}**"
                    )
                    scores = pd.DataFrame(
                        {
                            "Sentiment": list(aspect["scores"]),
                            "Score": list(aspect["scores"].values()),
                        }
                    ).set_index("Sentiment")
                    st.bar_chart(scores, height=170)
            else:
                st.info("No explicit aspect term detected.")

            if domain == "Restaurant":
                st.write("**Possible opinions without an explicit target**")
                if result["implicit"]:
                    for opinion in result["implicit"]:
                        st.write(
                            f"{opinion['category']} → "
                            f"**{opinion['sentiment'].upper()}** "
                            f"(score: {opinion['score']:.1%})"
                        )
                else:
                    st.write("None detected.")

st.caption(
    "Implicit category predictions are available for restaurant reviews. "
    "The models can make mistakes, particularly on unusual wording."
)