"""AskSense - first Streamlit draft (classical baseline).

The user types a question; the app predicts the TYPE of the answer
(coarse class + top fine classes) with the saved Logistic Regression models.

Run from the repository root:
    streamlit run app.py
"""

import re
from pathlib import Path

import joblib
import streamlit as st
from scipy.sparse import hstack

MODELS_DIR = Path(__file__).resolve().parent / "models"
COARSE_MODEL_FILE = "lr_coarse_with_stopwords.joblib"
FINE_MODEL_FILE = "lr_fine_with_stopwords.joblib"

COARSE_MEANING = {
    "ABBR": "Abbreviation",
    "DESC": "Description or definition",
    "ENTY": "Entity (a thing, animal, food, ...)",
    "HUM": "Human (a person or a group)",
    "LOC": "Location",
    "NUM": "Number (date, count, money, ...)",
}

EXAMPLE_QUESTIONS = [
    "Who wrote Hamlet?",
    "Where is the Eiffel Tower?",
    "How many people live in Jordan?",
    "What does NASA stand for?",
    "What is a black hole?",
]


def clean_question(text):
    """Same cleaning as src/preprocess.py, plus a space before punctuation like the TREC text."""
    text = re.sub(r"[^\x00-\x7f]", " ", text)
    text = text.replace("``", '"').replace("''", '"').lower()
    text = re.sub(r"([?,!])", r" \1", text)
    text = re.sub(r"\.$", " .", text)
    text = re.sub(r"'s\b", " 's", text)
    return re.sub(r"\s+", " ", text).strip()


@st.cache_resource
def load_bundle(file_name):
    """Load one saved model bundle once and keep it in memory."""
    return joblib.load(MODELS_DIR / file_name)


def predict_top(bundle, question, top=3):
    """Return the `top` most likely classes as (label, score) pairs."""
    cleaned = [clean_question(question)]
    features = hstack(
        [bundle["word_vectorizer"].transform(cleaned),
         bundle["char_vectorizer"].transform(cleaned)],
        format="csr",
    )
    classifier = bundle["classifier"]
    scores = classifier.predict_proba(features)[0]
    best = scores.argsort()[::-1][:top]
    return [(classifier.classes_[i], float(scores[i])) for i in best]


def set_question(text):
    """Button callback: put an example into the text box."""
    st.session_state["question"] = text


def show_prediction(question):
    """Predict and display the result for one question."""
    coarse_label, coarse_score = predict_top(load_bundle(COARSE_MODEL_FILE), question, top=1)[0]
    fine_top = predict_top(load_bundle(FINE_MODEL_FILE), question, top=3)

    st.subheader("Predicted answer type")
    st.success(f"{coarse_label}: {COARSE_MEANING.get(coarse_label, '')}")
    st.caption(f"Model score: {coarse_score:.0%} (Logistic Regression scores are often too confident, "
               "so read them as a ranking, not as a real probability)")

    st.subheader("Most likely fine classes")
    for label, score in fine_top:
        st.write(f"**{label}**")
        st.progress(min(max(score, 0.0), 1.0))

    if question.strip().lower().startswith("what"):
        st.info("Questions that start with 'what' are the hardest for this model "
                "(about 14% coarse errors on the test set), so double-check this one.")


def main():
    st.set_page_config(page_title="AskSense", page_icon="?")
    st.title("AskSense")
    st.write("Type an English question. The app predicts the **type of the answer** "
             "(not the answer itself).")

    missing = [f for f in (COARSE_MODEL_FILE, FINE_MODEL_FILE) if not (MODELS_DIR / f).exists()]
    if missing:
        st.error(f"Model files not found in {MODELS_DIR}: {', '.join(missing)}. "
                 "Run `python src/train_baseline.py` first.")
        st.stop()

    st.text_input("Your question", key="question", placeholder="e.g. Who painted the Mona Lisa?")

    st.write("Or try an example:")
    columns = st.columns(len(EXAMPLE_QUESTIONS))
    for column, example in zip(columns, EXAMPLE_QUESTIONS):
        column.button(example, on_click=set_question, args=(example,), use_container_width=True)

    question = st.session_state.get("question", "").strip()
    if question:
        show_prediction(question)

    with st.sidebar:
        st.header("About")
        st.write("Model: TF-IDF (words + characters) with Logistic Regression, trained on TREC (6 and 50 classes).")
        st.write("Validation accuracy: 90.1% (6 classes), 82.9% (50 classes).")
        st.write("Test accuracy: 89.0% (6 classes), 80.6% (50 classes).")


if __name__ == "__main__":
    main()
