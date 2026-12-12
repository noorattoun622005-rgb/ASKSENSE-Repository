# AskSense: Intelligent Question Understanding

AskSense reads a question and tries to figure out what kind of answer it's asking for. Is it asking about a person? A number? A place? A definition?

We're building this as our project for the Natural Language Processing course at JUST (2026/2027). We compare a classical model with a neural model, and we also test whether they still give the right answer when a question is asked in a different way.

**Team:** Noor Attoun, Shahed Alomari, Fatin Jadou, Duaa Asouly ([who did what](CONTRIBUTIONS.md))

## The idea

Some examples of what the system should do:

| Question | Main class | Detailed label |
|---|---|---|
| Who painted the Mona Lisa? | HUM (person) | HUM:ind |
| How far is it from Denver to Aspen? | NUM (number) | NUM:dist |
| What city hosted the 1992 Olympics? | LOC (place) | LOC:city |
| What does NASA stand for? | ABBR (abbreviation) | ABBR:exp |
| Why is the sky blue? | DESC (description) | DESC:reason |

There are 6 main classes and 50 detailed labels. We report accuracy and macro-F1 for both levels. Macro-F1 matters more for us because some classes are really small.

## What we want to find out

1. **Does the model read the whole question?** "What" starts 59% of the questions and shows up in all six classes. *What city...* is a place but *what year...* is a number. We want to see whether the models learn this or just look at the first word.
2. **Where does BERT actually help?** On the 6 main classes both models should do well. The 50 detailed labels are a lot harder, since some have only 4 examples, so we expect the real difference to show up there.
3. **What happens if we re-phrase the question?** We'll write around 100 new versions of test questions ourselves, like "Who wrote Hamlet?" → "Hamlet was written by whom?", and count how often each model changes its answer.

## Dataset

We use the TREC Question Classification dataset by Li & Roth (2002).

- Link: https://cogcomp.seas.upenn.edu/Data/QA/QC/ (also on Hugging Face as `CogComp/trec`)
- 5,452 training questions + 500 test questions, all in English
- Free for research and teaching

More details are in [data/README.md](data/README.md).

## What we found in the data

All of this is in [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb).

- Nothing is missing, no question is empty and every label is valid.
- ABBR is tiny (1.6% of the data), and some detailed labels have only 4 questions.
- The test set is mixed differently from training: there are more DESC questions and fewer HUM ones.
- Questions are short, around 10 words in train and 7.5 in test, and test questions are shorter in every class.
- There are 8,678 different words, and 60% of them appear only once.
- All the question words (what, how, who...) are on the usual stop-word list, so we keep stop words.
- Each class has its own phrases: "how many" for NUM, "stand for" for ABBR, "who was" for HUM.
- Things to clean: 71 repeated questions, 5 near-repeats, 10 questions that are also in the test set, 1 broken character and 394 old-style quotes.

![what questions by class](reports/figures/fig4_first_word.png)

"What" questions show up in every class.

## Our plan

![pipeline](reports/figures/fig0_pipeline.png)

- **Cleaning:** remove repeats and the questions that are also in the test set, fix the broken character and the quotes, lowercase everything, and keep stop words.
- **Split:** the official 500 test questions are only used at the very end. We take 10% of the training set for validation (seed 42).
- **Classical model:** TF-IDF (words, word pairs and character n-grams) + logistic regression. We'll also try Naive Bayes.
- **Neural model:** fine-tuned `bert-base-uncased`, and a BiLSTM if we have time.
- **App:** a Streamlit page where you type a question and get its class.

## Progress

- [x] Phase 1: dataset, data analysis, project plan
- [x] Phase 2: cleaning + classical model
- [ ] Phase 3: BERT, comparison, re-phrased questions, Streamlit app

## How to run it

You need Python 3.10 or newer.

```
git clone https://github.com/noorattoun622005-rgb/asksense.git
cd asksense
python -m venv .venv
# Windows: .venv\Scripts\activate
# Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Then open the notebook:

```
jupyter lab notebooks/01_eda.ipynb
```

The data is already in `data/raw/`. If you need to download it again, run `python src/download_data.py`. The notebook also works on Google Colab; it downloads the data by itself.

### Phase 2: the baseline system

Run everything from the main `asksense` folder, in this order:

```
python src/preprocess.py        # cleans the data and makes train/val/test
python src/train_baseline.py    # trains and tunes the classical models (about 10 minutes)
python src/evaluate.py          # runs the saved models on the test set
jupyter notebook notebooks/05_error_analysis.ipynb
streamlit run app.py
```

**1. Preprocessing.** You should see:

```
raw train: 5452
exact duplicates removed: 71
near duplicates removed: 5
test overlap removed: 11
clean train: 5365
train: 4828 | val: 537 | test: 500
```

The clean files are saved in `data/processed/` (`train.csv`, `val.csv`, `test.csv`) and the numbers for each step in `reports/preprocessing_summary.json`. The same steps, one per cell, are in `notebooks/02_preprocessing.ipynb`.

**2. Training.** `src/train_baseline.py` reads only `train.csv` and `val.csv`. It builds TF-IDF features (words 1–2 and characters 2–5), trains Logistic Regression and Naive Bayes for the 6 coarse classes and the 50 fine labels, with and without stop words, and chooses C, alpha and `min_df` on the validation set only. It saves 8 models in `models/` and the tuning tables in `reports/`.

**3. Evaluation.** `src/evaluate.py` is the only script that reads `test.csv`. It saves the results, the confusion matrix and `errors.csv` in `reports/`.

The models were trained with scikit-learn 1.6.1, so use the same version.

Model files are named `models/{lr|nb}_{coarse|fine}_{with_stopwords|no_stopwords}.joblib`.

## Folders

```
asksense/
├── README.md
├── CONTRIBUTIONS.md
├── requirements.txt
├── app.py                  Streamlit app
├── data/
│   ├── raw/                the original TREC files
│   ├── processed/          cleaned train/val/test files
│   └── README.md
├── notebooks/
│   ├── 01_eda.ipynb                data analysis
│   ├── 02_preprocessing.ipynb      cleaning, step by step
│   ├── 03_baseline_model.ipynb     training the classical models
│   ├── 04_evaluation.ipynb         test results
│   └── 05_error_analysis.ipynb     where the models fail
├── src/
│   ├── download_data.py
│   ├── preprocess.py       cleaning and splitting
│   ├── train_baseline.py   classical models (phase 2)
│   ├── train_neural.py     (phase 3)
│   └── evaluate.py         test evaluation
├── models/                 the 8 saved classical models
├── report/                 the phase 2 report
└── reports/                results, tuning tables, errors.csv, figures/
```

## Results

Test set (500 questions). The best classical model is Logistic Regression with stop words kept. Only 42 of the 50 detailed labels appear in the test set, so the Macro-F1 for 50 labels is computed over those 42.

| Model | Accuracy (6 classes) | Macro-F1 (6 classes) | Accuracy (50 labels) | Macro-F1 (50 labels) |
|---|---|---|---|---|
| TF-IDF + Logistic Regression | 89.00% | 87.89% | 80.60% | 70.91% |
| TF-IDF + Naive Bayes | 83.20% | 83.39% | 72.80% | 53.50% |
| BERT | coming in phase 3 | | | |

The full table (with and without stop words) is in `report/Baseline_System_report.docx` and `reports/evaluation_results.csv`.

## References

- Li, X., & Roth, D. (2002). Learning question classifiers. *COLING 2002.*
- Hovy, E., et al. (2001). Toward semantics-based answer pinpointing. *HLT 2001.*
- Devlin, J., et al. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. *NAACL 2019.*
