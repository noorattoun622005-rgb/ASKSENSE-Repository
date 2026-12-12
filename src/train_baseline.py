"""Classical baseline for AskSense (TREC-6 question classification).

What this script does
---------------------
1. Loads data/processed/train.csv and data/processed/val.csv (test.csv is NEVER opened).
2. Builds TF-IDF features: word-level (1-2 grams) + character-level (char_wb, 2-5 grams),
   stacked side by side. Vectorizers are fitted on the training questions only.
3. Trains Logistic Regression and Multinomial Naive Bayes for two separate targets:
   coarse (6 classes) and fine (50 classes).
4. Tunes on the validation set only:
       Logistic Regression : C in {0.1, 1, 10, 30, 100} x min_df in {1, 2, 3}
       Naive Bayes         : alpha in {0.001, 0.01, 0.05, 0.1, 0.5, 1.0} x min_df in {1, 2, 3}
   Selection metric: validation Macro-F1 (ties -> higher accuracy -> smaller C
   -> larger alpha -> larger min_df, so the choice is deterministic).
5. Repeats everything for two stop-word experiments:
       Experiment A: stop words kept in the word TF-IDF
       Experiment B: English stop words removed from the word TF-IDF only
   (the character TF-IDF and the CSV files are never changed).
6. Saves one joblib bundle per (classifier, target, experiment) = 8 bundles, plus reports.

Macro-F1 note
-------------
The validation split does not contain every fine class (only 46 of the 50 appear).
Macro-F1 is therefore computed over the classes that actually occur in the validation
labels. Otherwise a class with zero validation samples would count as F1 = 0 and
silently pull the score down. The number of scored classes is stored in the results.

Run from the repository root:
    python src/train_baseline.py
"""

import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.naive_bayes import MultinomialNB

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
SEED = 42

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

TEXT_COLUMN = "question"
TARGETS = {"coarse": 6, "fine": 50}  # target column -> expected number of classes
REQUIRED_COLUMNS = ["question", "coarse", "fine", "raw_question"]

# Hyperparameter grids (validation set only)
C_GRID = [0.1, 1.0, 10.0, 30.0, 100.0]           # Logistic Regression: weak -> strong fit
NB_ALPHA_GRID = [0.001, 0.01, 0.05, 0.1, 0.5, 1.0]  # Naive Bayes smoothing: small -> large
MIN_DF_GRID = [1, 2, 3]

# Feature settings (the two extractors required by the task)
WORD_SETTINGS = {"analyzer": "word", "ngram_range": (1, 2), "lowercase": True}
CHAR_SETTINGS = {"analyzer": "char_wb", "ngram_range": (2, 5), "lowercase": True}

# The two stop-word experiments. Only the word vectorizer is affected.
EXPERIMENTS = {
    "A_with_stopwords": {"label": "A", "stop_words": None, "file_tag": "with_stopwords"},
    "B_without_stopwords": {"label": "B", "stop_words": "english", "file_tag": "no_stopwords"},
}

CLASSIFIERS = ("logreg", "nb")
CLASSIFIER_FILE_TAG = {"logreg": "lr", "nb": "nb"}


# --------------------------------------------------------------------------- #
# Data loading and validation
# --------------------------------------------------------------------------- #
def validate_dataframe(df, name):
    """Check columns, missing values, empty text and the number of classes."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{name}: missing required columns {missing}")
    if df[REQUIRED_COLUMNS].isna().any().any():
        raise ValueError(f"{name}: found missing values in the required columns")
    if (df[TEXT_COLUMN].str.strip() == "").any():
        raise ValueError(f"{name}: found empty questions")
    for target, expected in TARGETS.items():
        n_classes = df[target].nunique()
        if n_classes > expected:
            raise ValueError(f"{name}: '{target}' has {n_classes} classes, expected at most {expected}")
    # Fine labels look like "ENTY:color"; the prefix must match the coarse label.
    if not (df["fine"].str.split(":").str[0] == df["coarse"]).all():
        raise ValueError(f"{name}: some fine labels do not match their coarse label")


def load_data():
    """Load train and validation data. The test file is deliberately never read."""
    train = pd.read_csv(DATA_DIR / "train.csv")
    val = pd.read_csv(DATA_DIR / "val.csv")
    validate_dataframe(train, "train.csv")
    validate_dataframe(val, "val.csv")

    # Every validation label must be known to the training set.
    for target in TARGETS:
        unseen = set(val[target]) - set(train[target])
        if unseen:
            raise ValueError(f"Validation '{target}' labels not present in train: {sorted(unseen)}")

    # No question may sit in both splits (leakage check).
    shared = set(train[TEXT_COLUMN]) & set(val[TEXT_COLUMN])
    if shared:
        raise ValueError(f"{len(shared)} questions appear in both train and validation")

    print(f"Loaded train: {len(train)} rows, validation: {len(val)} rows (test set not touched)")
    for target in TARGETS:
        print(f"  {target}: {train[target].nunique()} classes in train, {val[target].nunique()} in validation")
    return train, val


# --------------------------------------------------------------------------- #
# Feature extraction
# --------------------------------------------------------------------------- #
def build_vectorizers(min_df, stop_words):
    """Create the (unfitted) word and character TF-IDF vectorizers."""
    word_vec = TfidfVectorizer(min_df=min_df, stop_words=stop_words, **WORD_SETTINGS)
    char_vec = TfidfVectorizer(min_df=min_df, **CHAR_SETTINGS)
    return word_vec, char_vec


def extract_features(train_text, val_text, min_df, stop_words):
    """Fit both vectorizers on the training text only, then transform train and validation.

    Returns the fitted vectorizers and the combined (word | char) sparse matrices.
    """
    word_vec, char_vec = build_vectorizers(min_df, stop_words)
    with warnings.catch_warnings():
        # sklearn warns that a few words of its English stop list (e.g. "'s"-style
        # fragments) cannot be produced by the tokenizer. This is harmless here.
        warnings.filterwarnings("ignore", message=".*stop_words.*")
        Xw_train = word_vec.fit_transform(train_text)
    Xc_train = char_vec.fit_transform(train_text)

    Xw_val = word_vec.transform(val_text)
    Xc_val = char_vec.transform(val_text)

    X_train = hstack([Xw_train, Xc_train], format="csr")
    X_val = hstack([Xw_val, Xc_val], format="csr")
    return word_vec, char_vec, X_train, X_val


# --------------------------------------------------------------------------- #
# Models and evaluation
# --------------------------------------------------------------------------- #
def make_classifier(kind, C=None, alpha=1.0):
    """Create an unfitted classifier."""
    if kind == "logreg":
        # lbfgs handles the multinomial (softmax) loss for any number of classes.
        return LogisticRegression(
            C=C, class_weight="balanced", max_iter=2000, solver="lbfgs", random_state=SEED
        )
    if kind == "nb":
        return MultinomialNB(alpha=alpha)
    raise ValueError(f"Unknown classifier: {kind}")


def evaluate(y_true, y_pred):
    """Return validation accuracy and Macro-F1 (over the classes present in y_true)."""
    labels = sorted(set(y_true))
    return {
        "val_accuracy": float(accuracy_score(y_true, y_pred)),
        "val_macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "n_scored_classes": len(labels),
    }


# --------------------------------------------------------------------------- #
# Tuning
# --------------------------------------------------------------------------- #
def run_tuning(train, val):
    """Try every configuration and return one row per (experiment, target, classifier, params).

    Features do not depend on the target or classifier, so they are built once per
    (experiment, min_df) and reused.
    """
    rows = []
    for exp_name, exp in EXPERIMENTS.items():
        for min_df in MIN_DF_GRID:
            print(f"\n[{exp_name}] building features, min_df={min_df} ...")
            _, _, X_train, X_val = extract_features(
                train[TEXT_COLUMN], val[TEXT_COLUMN], min_df, exp["stop_words"]
            )
            print(f"    feature matrix: {X_train.shape[1]} columns")

            for target in TARGETS:
                y_train, y_val = train[target].values, val[target].values

                # Naive Bayes is tuned on alpha, Logistic Regression on C
                grid = [("nb", None, a) for a in NB_ALPHA_GRID] + [("logreg", C, None) for C in C_GRID]
                for kind, C, alpha in grid:
                    start = time.time()
                    clf = make_classifier(kind, C=C, alpha=alpha)
                    clf.fit(X_train, y_train)
                    metrics = evaluate(y_val, clf.predict(X_val))
                    elapsed = time.time() - start
                    rows.append({
                        "experiment": exp["label"],
                        "stop_words": exp["stop_words"] or "none",
                        "target": target,
                        "classifier": kind,
                        "C": C,
                        "alpha": alpha,
                        "min_df": min_df,
                        "n_features": int(X_train.shape[1]),
                        **metrics,
                        "fit_seconds": round(elapsed, 2),
                    })
                    param = f"C={C}" if kind == "logreg" else f"alpha={alpha}"
                    print(f"    {target:6s} {kind:6s} {param:10s} "
                          f"acc={metrics['val_accuracy']:.4f}  macroF1={metrics['val_macro_f1']:.4f}  "
                          f"({elapsed:.1f}s)")
    return pd.DataFrame(rows)


def select_best(results):
    """Pick the best row per (experiment, target, classifier).

    Order: highest Macro-F1, then accuracy, then smallest C, then largest alpha, then largest min_df.
    """
    best = {}
    for (exp, target, kind), group in results.groupby(["experiment", "target", "classifier"]):
        group = group.assign(_C=group["C"].fillna(0.0), _alpha=group["alpha"].fillna(0.0))
        group = group.sort_values(
            ["val_macro_f1", "val_accuracy", "_C", "_alpha", "min_df"],
            ascending=[False, False, True, False, False],
        )
        best[(exp, target, kind)] = group.iloc[0].drop(["_C", "_alpha"]).to_dict()
    return best


# --------------------------------------------------------------------------- #
# Saving
# --------------------------------------------------------------------------- #
def bundle_path(kind, target, exp_name):
    """Consistent file name, e.g. models/lr_fine_with_stopwords.joblib."""
    tag = EXPERIMENTS[exp_name]["file_tag"]
    return MODELS_DIR / f"{CLASSIFIER_FILE_TAG[kind]}_{target}_{tag}.joblib"


def save_best_models(train, val, best):
    """Refit each winning configuration on the training set and save a bundle.

    The refit uses exactly the same data and settings as during tuning (training set
    only), so the saved model reproduces the reported validation scores.
    Returns {bundle_file_name: path} and the final validation metrics per bundle.
    """
    saved = {}
    feature_cache = {}
    for (exp_label, target, kind), row in best.items():
        exp_name = next(k for k, v in EXPERIMENTS.items() if v["label"] == exp_label)
        exp = EXPERIMENTS[exp_name]
        min_df = int(row["min_df"])

        key = (exp_name, min_df)
        if key not in feature_cache:
            feature_cache[key] = extract_features(
                train[TEXT_COLUMN], val[TEXT_COLUMN], min_df, exp["stop_words"]
            )
        word_vec, char_vec, X_train, X_val = feature_cache[key]

        C = None if pd.isna(row["C"]) else float(row["C"])
        alpha = None if pd.isna(row["alpha"]) else float(row["alpha"])
        clf = make_classifier(kind, C=C, alpha=alpha)
        clf.fit(X_train, train[target].values)
        metrics = evaluate(val[target].values, clf.predict(X_val))

        bundle = {
            "word_vectorizer": word_vec,
            "char_vectorizer": char_vec,
            "classifier": clf,
            "target": target,
            "classifier_name": "LogisticRegression" if kind == "logreg" else "MultinomialNB",
            "experiment": exp_label,
            "stop_words": exp["stop_words"] or "none",
            "hyperparameters": {
                "C": C,
                "alpha": alpha,
                "min_df": min_df,
                "class_weight": "balanced" if kind == "logreg" else None,
                "max_iter": 2000 if kind == "logreg" else None,
                "random_state": SEED,
            },
            "feature_settings": {
                "word": {**WORD_SETTINGS, "min_df": min_df, "stop_words": exp["stop_words"]},
                "char": {**CHAR_SETTINGS, "min_df": min_df},
                "combination": "scipy.sparse.hstack([word_tfidf, char_tfidf])",
                "text_column": TEXT_COLUMN,
            },
            "classes": list(clf.classes_),
            "validation_metrics": metrics,
            "trained_on": "train.csv only",
            "sklearn_version": sklearn.__version__,
        }
        path = bundle_path(kind, target, exp_name)
        joblib.dump(bundle, path, compress=3)  # compress: ~7x smaller files
        saved[path.name] = {"path": str(path.relative_to(ROOT)), **metrics}
        print(f"  saved {path.relative_to(ROOT)}  "
              f"(acc={metrics['val_accuracy']:.4f}, macroF1={metrics['val_macro_f1']:.4f})")
    return saved


def load_bundle(path):
    """Load a saved bundle (convenience helper for the evaluation teammate)."""
    return joblib.load(path)


def predict_questions(bundle, questions):
    """Predict labels for cleaned question strings using a saved bundle.

    The questions must be cleaned the same way as the CSV files (use the `question`
    column of test.csv, not `raw_question`).
    """
    questions = list(questions)
    X = hstack(
        [bundle["word_vectorizer"].transform(questions), bundle["char_vectorizer"].transform(questions)],
        format="csr",
    )
    return bundle["classifier"].predict(X)


def write_reports(results, best, saved, train, val):
    """Write the tuning table, best configurations and training summary."""
    results.to_csv(REPORTS_DIR / "baseline_tuning_results.csv", index=False)

    best_json = {}
    for (exp_label, target, kind), row in best.items():
        exp_name = next(k for k, v in EXPERIMENTS.items() if v["label"] == exp_label)
        best_json.setdefault(f"experiment_{exp_name}", {}).setdefault(target, {})[kind] = {
            "C": None if pd.isna(row["C"]) else float(row["C"]),
            "alpha": None if pd.isna(row["alpha"]) else float(row["alpha"]),
            "min_df": int(row["min_df"]),
            "val_accuracy": row["val_accuracy"],
            "val_macro_f1": row["val_macro_f1"],
            "model_bundle": saved[bundle_path(kind, target, exp_name).name]["path"],
        }
    with open(REPORTS_DIR / "best_baseline_configs.json", "w") as f:
        json.dump(best_json, f, indent=2)

    summary = {
        "note": "Validation results only. No test-set result was computed or used.",
        "random_state": SEED,
        "sklearn_version": sklearn.__version__,
        "n_train": len(train),
        "n_validation": len(val),
        "grids": {"C": C_GRID, "min_df": MIN_DF_GRID, "nb_alpha": NB_ALPHA_GRID},
        "selection_rule": "highest validation Macro-F1; ties: accuracy, smaller C, larger alpha, larger min_df",
        "macro_f1_scoring": "over classes present in the validation labels",
        "n_configurations_tried": len(results),
        "n_models_saved": len(saved),
        "stop_words_comparison": {
            "A_with_stopwords": "word TF-IDF keeps all words",
            "B_without_stopwords": "word TF-IDF removes sklearn's English stop words; char TF-IDF unchanged",
        },
        "models": saved,
    }
    with open(REPORTS_DIR / "baseline_summary.json", "w") as f:
        json.dump(summary, f, indent=2)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    """Run loading, tuning, saving and reporting."""
    np.random.seed(SEED)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    train, val = load_data()

    print("\n=== Hyperparameter search (validation set only) ===")
    results = run_tuning(train, val)
    best = select_best(results)

    print("\n=== Saving best models ===")
    saved = save_best_models(train, val, best)
    write_reports(results, best, saved, train, val)

    print("\n=== Best validation configuration per experiment / target / model ===")
    for (exp_label, target, kind), row in sorted(best.items()):
        param = f"C={row['C']}" if kind == "logreg" else f"alpha={row['alpha']}"
        print(f"Exp {exp_label} | {target:6s} | {kind:6s} | {param:9s} min_df={int(row['min_df'])} | "
              f"Accuracy={row['val_accuracy']:.4f} | Macro-F1={row['val_macro_f1']:.4f}")

    print(f"\nModels saved in:  {MODELS_DIR}")
    print(f"Reports saved in: {REPORTS_DIR}")
    print("  - baseline_tuning_results.csv\n  - best_baseline_configs.json\n  - baseline_summary.json")


if __name__ == "__main__":
    main()
   
