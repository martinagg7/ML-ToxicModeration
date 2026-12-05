---
title: Trust in Automated Moderation
emoji: 🛡️
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.31.0
app_file: app.py
pinned: false
license: mit
---

# Trust in Automated Moderation of Toxic Comments

Interactive demo for the ECE 4424 / CS 4824 capstone project by Martina García González.

Type a comment and compare how three moderators classify it:

- **Blocklist**: blocks a comment if it contains a word from the [LDNOOBW](https://github.com/LDNOOBW/List-of-Dirty-Naughty-Obscene-and-Otherwise-Bad-Words) English list.
- **TF-IDF + logistic regression**: word unigrams and bigrams, trained on Jigsaw Unintended Bias. Blocks when P(toxic) ≥ 0.5.
- **DistilBERT**, with two models to choose from:
  - [Jigsaw](https://huggingface.co/Martinagg/toxic-distilbert-jigsaw): final model, fine-tuned with soft labels on Jigsaw Unintended Bias.
  - [Jigsaw + DynaHate + ToxiGen](https://huggingface.co/Martinagg/toxic-distilbert-external): experiment with 50,818 extra training sentences; better on HateCheck, slightly worse on Jigsaw.

**Abstention rule** for DistilBERT: P(toxic) below 0.3 is published, from 0.6 it is blocked, and the range in between goes to human review.

Run locally from the repository root: `streamlit run app/streamlit_app.py` (Streamlit) or `python app/app.py` (Gradio).

Code and report: https://github.com/martinagg7/ML-ToxicModeration
