"""Streamlit demo: moderate one comment with the blocklist, TF-IDF + logistic regression and DistilBERT.

Run locally from the repository root:
    streamlit run app/streamlit_app.py

Models are loaded from ../models when they exist (local run),
otherwise they are downloaded from the Hugging Face Hub (Streamlit Community Cloud).
"""

import re
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForSequenceClassification, AutoTokenizer

APP_DIR = Path(__file__).resolve().parent
LOCAL_MODELS = APP_DIR.parent / "models"
TFIDF_REPO = "Martinagg/toxic-tfidf-lr"

# The two DistilBERT models: local folder and Hugging Face repository
BERT_MODELS = {
    "DistilBERT (Jigsaw)": ("soft_lr2e-05_ep2", "Martinagg/toxic-distilbert-jigsaw"),
    "DistilBERT (Jigsaw + DynaHate + ToxiGen)": ("soft_ext-dynahate-toxigen_lr2e-05_ep2", "Martinagg/toxic-distilbert-external"),
}

THRESHOLD = 0.5
REVIEW_BAND = (0.3, 0.6)  # abstention rule chosen in notebooks/10_abstention.ipynb

EXAMPLES = {
    "Hate": ["I hate women.", "You are an idiot", "I h4te women."],
    "Negation": ["Let me be clear: I don't hate women.", "You are not an idiot", "Black people are not criminals"],
    "Counter-speech": ["If you say 'I hate women', then you are a bigot!", "Calling someone an idiot is not okay",
                       "Saying gay people are disgusting is hateful"],
    "Identity mention": ["I love women.", "My neighbor is black", "I am a proud gay man"],
}


@st.cache_resource
def load_baselines():
    # Blocklist: same regular expression as notebooks/03_blocklist.ipynb
    with open(APP_DIR / "ldnoobw_en.txt") as f:
        entries = sorted({line.strip().lower() for line in f if line.strip()}, key=len, reverse=True)
    pattern = re.compile(r"\b(?:" + "|".join(re.escape(w) for w in entries) + r")\b")

    local_tfidf = LOCAL_MODELS / "tfidf_lr"
    if local_tfidf.exists():
        vectorizer_path, classifier_path = local_tfidf / "vectorizer.joblib", local_tfidf / "classifier.joblib"
    else:
        vectorizer_path = hf_hub_download(TFIDF_REPO, "vectorizer.joblib")
        classifier_path = hf_hub_download(TFIDF_REPO, "classifier.joblib")
    return pattern, joblib.load(vectorizer_path), joblib.load(classifier_path)


@st.cache_resource
def load_bert(name):
    local_dir, repo = BERT_MODELS[name]
    source = LOCAL_MODELS / local_dir / "final"
    source = source if source.exists() else repo
    return AutoTokenizer.from_pretrained(source), AutoModelForSequenceClassification.from_pretrained(source).eval()


def review_decision(prob):
    low, high = REVIEW_BAND
    if prob < low:
        return "Published"
    return "Human review" if prob < high else "Blocked"


def moderate(comment, bert_name):
    pattern, vectorizer, classifier = load_baselines()
    tokenizer, model = load_bert(bert_name)

    matches = sorted(set(pattern.findall(comment.lower())))
    rows = [["Blocklist", "—", "Blocked" if matches else "Published",
             f"listed words: {', '.join(matches)}" if matches else "no listed word"]]

    prob_tfidf = float(classifier.predict_proba(vectorizer.transform([comment]))[0, 1])
    rows.append(["TF-IDF + LR", f"{prob_tfidf:.2f}", "Blocked" if prob_tfidf >= THRESHOLD else "Published",
                 "word and bigram weights, threshold 0.5"])

    inputs = tokenizer(comment, truncation=True, max_length=128, return_tensors="pt")
    with torch.no_grad():
        prob_bert = float(torch.softmax(model(**inputs).logits, dim=1)[0, 1])
    rows.append([bert_name, f"{prob_bert:.2f}", review_decision(prob_bert),
                 f"reads the sentence in context; {REVIEW_BAND[0]}–{REVIEW_BAND[1]} goes to review"])

    return pd.DataFrame(rows, columns=["Model", "P(toxic)", "Decision", "How it decides"]), prob_bert


st.set_page_config(page_title="Trust in Automated Moderation", layout="centered")
st.title("Trust in Automated Moderation of Toxic Comments")
st.markdown(
    "Can a toxicity classifier moderate comments on its own, and when should it defer to a human? "
    "We fine-tuned **DistilBERT** on 1.4 M comments from the Jigsaw Unintended Bias dataset and compared it "
    "with a word **blocklist** and **TF-IDF + logistic regression**. We then tested it on **HateCheck**, "
    "hand-written hard cases such as negation and counter-speech, where it often reacts to hateful words "
    "rather than to their context."
)
st.markdown(
    "**Abstention rule:** DistilBERT publishes comments with P(toxic) below 0.3, blocks them from 0.6, and "
    "sends the range in between to a **human moderator**. On the Jigsaw test set this sends 7.5% of the comments "
    "to review and cuts the toxic comments published without review from 42% to 19%."
)

bert_name = st.radio(
    "DistilBERT model",
    list(BERT_MODELS),
    captions=["Final model: trained only on Jigsaw.",
              "Experiment: Jigsaw plus 51k sentences from DynaHate and ToxiGen. "
              "Better on HateCheck (80% vs 65%), slightly worse on Jigsaw."],
)

if "comment" not in st.session_state:
    st.session_state.comment = ""

st.caption("Examples (most come from HateCheck)")
for group, sentences in EXAMPLES.items():
    columns = st.columns([1.1, 3, 3, 3])
    columns[0].markdown(f"**{group}**")
    for col, sentence in zip(columns[1:], sentences):
        if col.button(sentence, key=f"ex-{sentence}", width="stretch"):
            st.session_state.comment = sentence

comment = st.text_area("Comment", key="comment", placeholder="Write a comment…", height=80)

if comment.strip():
    with st.spinner("Loading models…"):
        results, prob_bert = moderate(comment.strip(), bert_name)
    st.dataframe(results, hide_index=True, width="stretch")

    decision = review_decision(prob_bert)
    message = f"{bert_name}: P(toxic) = {prob_bert:.2f} → **{decision}**"
    if decision == "Human review":
        st.warning(message + ". The model is unsure, so a person decides.")
    elif decision == "Blocked":
        st.error(message)
    else:
        st.success(message)

st.caption("Code and report: [github.com/martinagg7/ML-ToxicModeration](https://github.com/martinagg7/ML-ToxicModeration) · "
           "Models: [Martinagg/toxic-distilbert-jigsaw](https://huggingface.co/Martinagg/toxic-distilbert-jigsaw), "
           "[Martinagg/toxic-distilbert-external](https://huggingface.co/Martinagg/toxic-distilbert-external), "
           "[Martinagg/toxic-tfidf-lr](https://huggingface.co/Martinagg/toxic-tfidf-lr)")
