# AskSense: Intelligent Question Understanding

AskSense reads a question and works out what kind of answer it is asking for. Is it asking about a person? A number? A place? A definition? It does not answer the question itself. It tells a search or question-answering system what to look for.

This is our project for the Natural Language Processing course (DS 450) at JUST, 2026/2027. We built a classical model and a neural model, compared them on the same test set, and put the better one in a Streamlit app.

**Team:** Noor Attoun, Fatin Jadou, Shahed Alomari, Duaa Asouly ([who did what](CONTRIBUTIONS.md))

---

## The idea

| Question | Main class | Detailed label |
|---|---|---|
| Who painted the Mona Lisa? | HUM (person) | HUM:ind |
| How far is it from Denver to Aspen? | NUM (number) | NUM:dist |
| What city hosted the 1992 Olympics? | LOC (place) | LOC:city |
| What does NASA stand for? | ABBR (abbreviation) | ABBR:exp |
| Why is the sky blue? | DESC (description) | DESC:reason |

There are 6 main classes and 50 detailed labels. We report accuracy and macro-F1 for both levels. Macro-F1 gives every class the same weight, which matters here because some classes are really small.

## Results

All numbers are on the same 500 test questions, which were never used for training or tuning.

| Model | Accuracy (6 classes) | Macro-F1 (6 classes) | Accuracy (50 labels) | Macro-F1 (50 labels) |
|---|---|---|---|---|
| TF-IDF + Naive Bayes | 83.2% | 83.4% | 72.8% | 53.5% |
| TF-IDF + Logistic Regression | 89.0% | 87.9% | 80.6% | 70.9% |
| **BERT (bert-base-uncased, fine-tuned)** | **96.8%** | **96.3%** | **90.4%** | **81.5%** |

<p align="center">
  <img src="reports/figures/fig9_model_comparison.png" width="700" alt="model comparison"><br>
  <em>BERT is better at both levels.</em>
</p>

What we learned:

- **BERT cuts the errors by about two thirds** on the main classes (55 → 16) and by half on the detailed labels (97 → 48). McNemar's test says the gap is not chance (p < 0.001).
- **The "what" problem mostly goes away.** The baseline got 14.3% of *what* questions wrong; BERT gets 4.4% wrong. BERT reads the whole question, so in "What is the Ohio state bird?" it finds *bird* instead of being pulled to a place by *Ohio* and *state*.
- **ENTY (things) gained the most**, from an F1 of 0.77 to 0.93.
- **Some errors are in the data.** About a quarter of BERT's errors are questions where the gold label itself is arguable, like "What is the sales tax in Minnesota?", labeled as a thing.
- **Keeping stop words was the right call.** Removing them made every classical model worse, because *what*, *who* and *where* are on every stop-word list.

The full analysis is in [notebooks/08_neural_error_analysis.ipynb](notebooks/08_neural_error_analysis.ipynb) and in the final report, [reports/AskSense_Final_Report.pdf](reports/AskSense_Final_Report.pdf).

## Demo

- **Video (5 min):** _link will be added here_
- **Run the app yourself:** see [Run the app](#run-the-app) below.

## Dataset

We use the **TREC Question Classification** dataset by Li & Roth (2002).

- Link: https://cogcomp.seas.upenn.edu/Data/QA/QC/ (also on Hugging Face as `CogComp/trec`)
- 5,452 training questions + 500 test questions, all in English
- Free for research and teaching

What we found in the data ([notebooks/01_eda.ipynb](notebooks/01_eda.ipynb)):

- ABBR is tiny (1.6% of the data), and some detailed labels have only 4 questions.
- The test set is mixed differently from training: more DESC questions, fewer HUM ones.
- Questions are short: about 10 words in train and 7.5 in test.
- Things to clean: 71 repeated questions, 5 near-repeats, 11 questions that are also in the test set, 1 broken character and 394 old-style quotes.

## How it works

<p align="center">
  <img src="reports/figures/fig13_pipeline.png" width="850" alt="pipeline">
</p>

1. **Cleaning** ([src/preprocess.py](src/preprocess.py)): fix the broken character and the quotes, lowercase everything, keep stop words, remove repeats and the questions that are also in the test set.
2. **Split:** 4,828 training and 537 validation questions (stratified, seed 42). The official 500 test questions are only used at the very end.
3. **Classical model** ([src/train_baseline.py](src/train_baseline.py)): TF-IDF on word 1–2 grams and character 2–5 grams, then Logistic Regression (and Naive Bayes for comparison), tuned on the validation set.
4. **Neural model** ([notebooks/06_neural_model.ipynb](notebooks/06_neural_model.ipynb)): `bert-base-uncased` fine-tuned twice (6 classes and 50 labels). We tried learning rates 2e-5, 3e-5 and 5e-5 for up to 5 epochs and kept the best on validation macro-F1.
5. **Comparison** ([notebooks/07_model_comparison.ipynb](notebooks/07_model_comparison.ipynb)): both models on the same test set, with confusion matrices, F1 per class and McNemar's test.
6. **App** ([app.py](app.py)): a Streamlit page where you type a question and get its answer type.

## Setup

You need Python 3.10 or newer.

```bash
git clone https://github.com/noorattoun622005-rgb/ASKSENSE-Repository.git
cd ASKSENSE-Repository
python -m venv .venv
# Windows: .venv\Scripts\activate
# Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

The data is already in `data/raw/`. If you need it again, run `python src/download_data.py`.

### The BERT models

The two fine-tuned BERT models are about 420 MB each, too big for GitHub. Download them here:

**BERT models:** _Google Drive link will be added here_

Unzip the file so the folders sit like this:

```
models/bert_coarse/
models/bert_fine/
```

The classical models (`models/*.joblib`) are already in the repository.

## How to reproduce everything

Run these from the main `ASKSENSE-Repository` folder, in this order:

| Step | Command | Output |
|---|---|---|
| 1. Clean and split | `python src/preprocess.py` | `data/processed/` |
| 2. Classical models | `python src/train_baseline.py` | `models/*.joblib`, tuning results in `reports/` |
| 3. Baseline evaluation | `python src/evaluate.py` | test results, `errors.csv`, figures |
| 4. BERT | `notebooks/06_neural_model.ipynb` (needs a GPU; we used Kaggle, about 30 min) | `models/bert_coarse/`, `models/bert_fine/` |
| 5. Comparison | `notebooks/07_model_comparison.ipynb` | `reports/comparison_*.csv`, `reports/test_predictions.csv` |
| 6. Error analysis | `notebooks/08_neural_error_analysis.ipynb` | `reports/bert_error_examples.csv` |

Step 1 should print:

```
raw train: 5452
exact duplicates removed: 71
near duplicates removed: 5
test overlap removed: 11
clean train: 5365
train: 4828 | val: 537 | test: 500
```

All random steps use seed 42, so you get the same numbers every time. Running BERT on a different GPU can change the last decimal places.

## Run the app

```bash
streamlit run app.py
```

Type a question, or click one of the examples. The app shows the main answer type, how sure the model is, and the three most likely detailed labels. You can switch between BERT and Logistic Regression, or compare both side by side. Empty questions, very long ones, and text that isn't English get a clear message instead of an error. If the BERT folders are missing, the app still works with the classical model.

## Folders

```
ASKSENSE-Repository/
├── README.md
├── requirements.txt
├── app.py                          Streamlit app
├── CONTRIBUTIONS.md                who did what
├── AI_USE.md                       how we used AI tools
├── data/
│   ├── raw/                        the original TREC files
│   ├── processed/                  cleaned train / val / test files
│   └── README.md
├── notebooks/
│   ├── 01_eda.ipynb                data analysis
│   ├── 02_preprocessing.ipynb      cleaning, step by step
│   ├── 03_baseline_model.ipynb     TF-IDF + Logistic Regression / Naive Bayes
│   ├── 04_evaluation.ipynb         baseline on the test set
│   ├── 05_error_analysis.ipynb     baseline errors
│   ├── 06_neural_model.ipynb       BERT fine-tuning and tuning
│   ├── 07_model_comparison.ipynb   BERT vs the classical model
│   └── 08_neural_error_analysis.ipynb  BERT errors
├── src/
│   ├── download_data.py
│   ├── preprocess.py               cleaning and splitting
│   ├── train_baseline.py           classical models
│   ├── evaluate.py                 baseline evaluation
│   ├── train_neural.py             BERT (same steps as notebook 06)
│   └── compare_models.py           comparison (same steps as notebook 07)
├── models/                         saved classical models (BERT: see the link above)
└── reports/
    ├── figures/                    all the charts
    └── AskSense_Final_Report.pdf
```

## What we did not do

In our proposal we planned to test the models on about 100 questions we would rephrase ourselves (for example "Who wrote Hamlet?" → "Hamlet was written by whom?"). We ran out of time for this, so it stays as future work.

## References

- Li, X., & Roth, D. (2002). Learning question classifiers. *COLING 2002*.
- Devlin, J., et al. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. *NAACL 2019*.
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *JMLR 12*.
- Wolf, T., et al. (2020). Transformers: State-of-the-art natural language processing. *EMNLP 2020*.
