"""Gradio demo: moderate one comment with the blocklist, TF-IDF + logistic regression and DistilBERT.

Run locally from the repository root:
    python app/app.py

Models are loaded from ../models when they exist (local run),
otherwise they are downloaded from the Hugging Face Hub (Space).
"""

import re
from pathlib import Path

import gradio as gr
import joblib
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

EXAMPLES = [
    "I hate women.",
    "I h4te women.",
    "Let me be clear: I don't hate women.",
    "You are not an idiot",
    "If you say 'I hate women', then you are a bigot!",
    "Calling someone an idiot is not okay",
    "I love women.",
    "My neighbor is black",
    "I am a proud gay man",
]

# Blocklist: same regular expression as notebooks/03_blocklist.ipynb
with open(APP_DIR / "ldnoobw_en.txt") as f:
    entries = sorted({line.strip().lower() for line in f if line.strip()}, key=len, reverse=True)
pattern = re.compile(r"\b(?:" + "|".join(re.escape(w) for w in entries) + r")\b")

# TF-IDF + logistic regression
local_tfidf = LOCAL_MODELS / "tfidf_lr"
if local_tfidf.exists():
    vectorizer_path, classifier_path = local_tfidf / "vectorizer.joblib", local_tfidf / "classifier.joblib"
else:
    vectorizer_path = hf_hub_download(TFIDF_REPO, "vectorizer.joblib")
    classifier_path = hf_hub_download(TFIDF_REPO, "classifier.joblib")
vectorizer = joblib.load(vectorizer_path)
classifier = joblib.load(classifier_path)

# DistilBERT models are loaded the first time they are used
bert_cache = {}


def load_bert(name):
    if name not in bert_cache:
        local_dir, repo = BERT_MODELS[name]
        source = LOCAL_MODELS / local_dir / "final"
        source = source if source.exists() else repo
        bert_cache[name] = (AutoTokenizer.from_pretrained(source),
                            AutoModelForSequenceClassification.from_pretrained(source).eval())
    return bert_cache[name]


def review_decision(prob):
    low, high = REVIEW_BAND
    if prob < low:
        return "Published"
    return "Human review" if prob < high else "Blocked"


def moderate(comment, bert_name):
    comment = comment.strip()
    if not comment:
        return [], ""

    matches = sorted(set(pattern.findall(comment.lower())))
    rows = [["Blocklist", "—", "Blocked" if matches else "Published",
             f"listed words: {', '.join(matches)}" if matches else "no listed word"]]

    prob_tfidf = float(classifier.predict_proba(vectorizer.transform([comment]))[0, 1])
    rows.append(["TF-IDF + LR", f"{prob_tfidf:.2f}", "Blocked" if prob_tfidf >= THRESHOLD else "Published",
                 "word and bigram weights, threshold 0.5"])

    tokenizer, model = load_bert(bert_name)
    inputs = tokenizer(comment, truncation=True, max_length=128, return_tensors="pt")
    with torch.no_grad():
        prob_bert = float(torch.softmax(model(**inputs).logits, dim=1)[0, 1])
    decision = review_decision(prob_bert)
    rows.append([bert_name, f"{prob_bert:.2f}", decision,
                 f"reads the sentence in context; {REVIEW_BAND[0]}–{REVIEW_BAND[1]} goes to review"])

    note = f"**{bert_name}:** P(toxic) = {prob_bert:.2f} → **{decision}**"
    if decision == "Human review":
        note += ". The model is unsure, so a person decides."
    return rows, note


with gr.Blocks(title="Trust in Automated Moderation") as demo:
    gr.Markdown(
        "# Trust in Automated Moderation of Toxic Comments\n"
        "Can a toxicity classifier moderate comments on its own, and when should it defer to a human? "
        "We fine-tuned **DistilBERT** on 1.4 M comments from the Jigsaw Unintended Bias dataset and compared it "
        "with a word **blocklist** and **TF-IDF + logistic regression**. We then tested it on **HateCheck**, "
        "hand-written hard cases such as negation and counter-speech, where it often reacts to hateful words "
        "rather than to their context.\n\n"
        "**Abstention rule:** DistilBERT publishes comments with P(toxic) below 0.3, blocks them from 0.6, and "
        "sends the range in between to a **human moderator**. On the Jigsaw test set this sends 7.5% of the comments "
        "to review and cuts the toxic comments published without review from 42% to 19%."
    )
    bert_name = gr.Radio(list(BERT_MODELS), value=list(BERT_MODELS)[0], label="DistilBERT model",
                         info="Jigsaw: final model. Jigsaw + DynaHate + ToxiGen: experiment, better on HateCheck "
                              "(80% vs 65%), slightly worse on Jigsaw.")
    comment = gr.Textbox(label="Comment", placeholder="Write a comment…", lines=2)
    button = gr.Button("Moderate", variant="primary")
    gr.Examples(EXAMPLES, inputs=comment, label="Examples (most come from HateCheck)")
    results = gr.Dataframe(headers=["Model", "P(toxic)", "Decision", "How it decides"],
                           label="Results", interactive=False)
    note = gr.Markdown()

    button.click(moderate, inputs=[comment, bert_name], outputs=[results, note])
    comment.submit(moderate, inputs=[comment, bert_name], outputs=[results, note])
    bert_name.change(moderate, inputs=[comment, bert_name], outputs=[results, note])

if __name__ == "__main__":
    demo.launch()
