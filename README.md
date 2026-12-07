# Trust in Automated Moderation of Toxic Comments

**When can a toxicity classifier decide alone, and when should it defer to a human?**

[![Live demo](https://img.shields.io/badge/Live_demo-toxicmoderation.streamlit.app-FF4B4B?logo=streamlit&logoColor=white)](https://toxicmoderation.streamlit.app)
[![Model](https://img.shields.io/badge/🤗_Model-toxic--distilbert--jigsaw-FFD21E)](https://huggingface.co/Martinagg/toxic-distilbert-jigsaw)

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.11-EE4C2C?logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/🤗_Transformers-5.21-FFD21E)
![DistilBERT](https://img.shields.io/badge/DistilBERT-base--uncased-555555)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-3.1-150458?logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-2.4-013243?logo=numpy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-3.11-11557C)
![CUDA](https://img.shields.io/badge/CUDA-12.8-76B900?logo=nvidia&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)
![Gradio](https://img.shields.io/badge/Gradio-app-F97316?logo=gradio&logoColor=white)
![conda](https://img.shields.io/badge/conda-env-44A833?logo=anaconda&logoColor=white)

Capstone project for ECE 4424 / CS 4824 — Martina García González.

---

## Overview

Trust & Safety teams often moderate with keyword blocklists that ignore context. On **1.8 M Jigsaw comments** we compare three moderators:

| Moderator | Idea |
|---|---|
| **Blocklist** | Blocks if the comment contains a word from the LDNOOBW list (current practice) |
| **TF-IDF + LR** | Word unigrams and bigrams, logistic regression |
| **DistilBERT** | Contextual model fine-tuned with soft labels (final model) |

DistilBERT is then wrapped in an **abstention rule** that sends uncertain comments to human review.

## Data

Jigsaw Unintended Bias: only 8% of comments are toxic, but comments that mention an identity are toxic much more often.

<p align="center"><img src="reports/poster/plots/no_weights/toxic_by_identity.png" width="750"></p>

## Results (Jigsaw test, 177,635 comments)

| Model | Precision ↑ | Recall ↑ | F1 ↑ | PR-AUC ↑ | FPR ↓ |
|---|---|---|---|---|---|
| Blocklist | 0.27 | 0.10 | 0.15 | — | 2.3% |
| TF-IDF + LR | 0.73 | 0.53 | 0.61 | 0.69 | 1.7% |
| **DistilBERT** | **0.81** | **0.58** | **0.67** | **0.78** | **1.2%** |

Threshold 0.5. FPR = non-toxic comments wrongly blocked.

<p align="center"><img src="reports/poster/plots/no_weights/pr_curves.png" width="450"></p>

### Identity bias

All models block innocent comments that mention an identity more often than average. DistilBERT reduces this bias, but does not remove it.

<p align="center"><img src="reports/poster/plots/no_weights/fpr_by_identity.png" width="850"></p>

### Uncertainty

Errors concentrate where the annotators themselves disagree, and there DistilBERT's probability stays close to 0.5.

<p align="center">
  <img src="reports/poster/plots/no_weights/errors_by_band.png" width="420">
  <img src="reports/poster/plots/no_weights/prob_by_band.png" width="420">
</p>

## Abstention rule

| P(toxic) | Decision |
|---|---|
| < 0.3 | Publish |
| 0.3 – 0.6 | **Human review** |
| ≥ 0.6 | Block |

| Test set | No review | Rule 0.3–0.6 |
|---|---|---|
| Comments sent to review ↓ | 0% | 7.5% |
| Wrong automatic decisions ↓ | 4.5% | 2.0% |
| Toxic comments published unseen ↓ | 42.4% | 19.2% |
| Innocent comments blocked unseen ↓ | 1.2% | 0.4% |

## Demo

Try the three moderators and the abstention rule: **[toxicmoderation.streamlit.app](https://toxicmoderation.streamlit.app)**

```bash
streamlit run app/streamlit_app.py   # or: python app/app.py (Gradio)
```

## Repository

```
notebooks/   01 EDA → 11 bootstrap (baselines, DistilBERT, HateCheck, calibration, abstention)
src/         DistilBERT training and prediction
configs/     training configurations
scripts/     run queues and poster figures
app/         Streamlit and Gradio demo
reports/     milestone report and poster
final_report/ final paper (LaTeX)
```

```bash
conda env create -f environment.yml
conda activate toxic-mod
```
