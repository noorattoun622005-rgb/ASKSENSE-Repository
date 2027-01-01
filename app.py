"""AskSense - Streamlit app for question classification by expected answer type.

The user types an English question. The app predicts the TYPE of the answer
(one of 6 coarse classes and the most likely fine classes), not the answer itself.
Two models can be used: the fine-tuned BERT model (default) and the classical
TF-IDF + Logistic Regression baseline, so the user can compare them.

Run from the main folder of the repository:
    streamlit run app.py
"""

import re
from pathlib import Path

import joblib
import streamlit as st
from scipy.sparse import hstack

MODELS_DIR = Path(__file__).resolve().parent / "models"
MAX_CHARS = 300
MAX_WORDS = 50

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
    "How many people live in Jordan?",
    "What does NASA stand for?",
    "Where is the Eiffel Tower?",
    "What is the Ohio state bird?",
]


def clean_question(text):
    """Same cleaning as src/preprocess.py, plus a space before punctuation like the TREC text."""
    text = re.sub(r"[^\x00-\x7f]", " ", text)
    text = text.replace("``", '"').replace("''", '"').lower()
    text = re.sub(r"([?,!])", r" \1", text)
    text = re.sub(r"\.$", " .", text)
    text = re.sub(r"'s\b", " 's", text)
    return re.sub(r"\s+", " ", text).strip()


def check_input(text):
    """Return (error, warning) messages for empty, too long or invalid input."""
    if not text.strip():
        return "Please type a question first.", None
    if len(text) > MAX_CHARS or len(text.split()) > MAX_WORDS:
        return f"The question is too long. Please keep it under {MAX_WORDS} words.", None
    if len(re.findall(r"[A-Za-z]", text)) < 3:
        return "Please type an English question (the model was trained on English only).", None
    if re.search(r"[^\x00-\x7f]", text):
        return None, "Some non-English characters were removed before prediction."
    if not text.strip().endswith("?"):
        return None, "This does not look like a question. The prediction may be less reliable."
    return None, None


def bert_available():
    """True when both fine-tuned BERT models are in the models folder."""
    return all((MODELS_DIR / f"bert_{t}" / "config.json").exists() for t in ("coarse", "fine"))


@st.cache_resource
def load_lr(target):
    """Load the saved Logistic Regression bundle once."""
    return joblib.load(MODELS_DIR / f"lr_{target}_with_stopwords.joblib")


@st.cache_resource
def load_bert(target):
    """Load the fine-tuned BERT model and its tokenizer once."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    path = MODELS_DIR / f"bert_{target}"
    return AutoTokenizer.from_pretrained(path), AutoModelForSequenceClassification.from_pretrained(path).eval()


def predict(model_name, target, question, top=3):
    """Return the `top` most likely classes as (label, probability) pairs."""
    cleaned = clean_question(question)
    if model_name == "BERT":
        import torch
        tok, model = load_bert(target)
        with torch.no_grad():
            probs = torch.softmax(model(**tok(cleaned, return_tensors="pt", truncation=True, max_length=64)).logits, dim=1)[0]
        labels = [model.config.id2label[i] for i in range(len(probs))]
        probs = probs.tolist()
    else:
        b = load_lr(target)
        X = hstack([b["word_vectorizer"].transform([cleaned]), b["char_vectorizer"].transform([cleaned])], format="csr")
        probs = b["classifier"].predict_proba(X)[0].tolist()
        labels = list(b["classifier"].classes_)
    ranked = sorted(zip(labels, probs), key=lambda p: p[1], reverse=True)
    return ranked[:top]


def show_result(model_name, question):
    """Display the coarse answer type, its confidence and the top fine classes."""
    coarse, conf = predict(model_name, "coarse", question, top=1)[0]
    st.markdown(f"#### {model_name}")
    st.success(f"**{coarse}**: {COARSE_MEANING.get(coarse, '')}")
    st.progress(conf, text=f"Confidence: {conf:.0%}")
    if conf < 0.5:
        st.caption("Low confidence: the model is not sure about this question.")
    st.write("Most likely fine classes:")
    for label, p in predict(model_name, "fine", question):
        st.write(f"- `{label}`: {p:.0%}")


def set_question(text):
    """Button callback: put an example into the text box."""
    st.session_state["question"] = text


def main():
    st.set_page_config(page_title="AskSense", page_icon="?")
    st.title("AskSense")
    st.write("Type an English question. The app predicts the **type of the answer** (not the answer itself).")

    models = (["BERT"] if bert_available() else []) + ["Logistic Regression"]
    if not bert_available():
        st.info("BERT models were not found in models/, so only the classical model is available. "
                "See the README for the download link.")

    with st.sidebar:
        st.header("Settings")
        model_name = st.radio("Model", models)
        compare = len(models) > 1 and st.checkbox("Compare both models")
        st.header("About")
        st.write("Trained on the TREC question classification dataset: 6 coarse and 50 fine classes.")
        st.write("Test accuracy of the classical model: 89.0% (6 classes), 80.6% (50 classes).")

    st.text_input("Your question", key="question", placeholder="e.g. Who painted the Mona Lisa?")
    st.write("Or try an example:")
    cols = st.columns(len(EXAMPLE_QUESTIONS))
    for col, ex in zip(cols, EXAMPLE_QUESTIONS):
        col.button(ex, on_click=set_question, args=(ex,), use_container_width=True)

    question = st.session_state.get("question", "")
    if st.button("Classify", type="primary") or question:
        error, warning = check_input(question)
        if error:
            st.warning(error)
            return
        if warning:
            st.caption(warning)
        if compare:
            left, right = st.columns(2)
            with left:
                show_result("BERT", question)
            with right:
                show_result("Logistic Regression", question)
        else:
            show_result(model_name, question)


if __name__ == "__main__":
    main()
