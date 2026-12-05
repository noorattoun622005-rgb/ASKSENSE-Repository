#!/usr/bin/env python3
"""AskSense evaluation stage (TREC question classification).

Evaluates the eight saved baseline bundles on the held-out test set.
Nothing is retrained and no vectorizer is fitted: bundles are only loaded
and used for prediction.

Example:
    python src/evaluate.py
"""
# %% CELL 1
import argparse
import hashlib
import json
import platform
import re
import shutil
import subprocess
import sys
import warnings
import zipfile
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.sparse import hstack
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score,
                             precision_recall_fscore_support)

IN_NOTEBOOK = "ipykernel" in sys.modules
if not IN_NOTEBOOK:
    matplotlib.use("Agg")          # no display needed when run as a script
import matplotlib.pyplot as plt

SEED = 42
np.random.seed(SEED)
EXPECTED_SKLEARN_VERSION = "1.6.1"   # version used to save the models

TEXT_COLUMN = "question"
REQUIRED_COLUMNS = ["question", "raw_question", "coarse", "fine"]
COARSE_ORDER = ["ABBR", "DESC", "ENTY", "HUM", "LOC", "NUM"]
N_FINE_EXPECTED = 50
EXPECTED_BUNDLE_KEYS = [
    "word_vectorizer", "char_vectorizer", "classifier", "target", "classifier_name",
    "experiment", "stop_words", "hyperparameters", "feature_settings", "classes",
    "validation_metrics", "trained_on", "sklearn_version"]
REPORT_FILES = ["baseline_summary.json", "best_baseline_configs.json",
                "baseline_tuning_results.csv"]

CLF_TAGS = {"lr": "LogisticRegression", "nb": "MultinomialNB"}
STOP_TAGS = {"with_stopwords": {"experiment": "A", "stop_words": "none"},
             "no_stopwords": {"experiment": "B", "stop_words": "english"}}
# model_name -> what the bundle must contain (file name = model_name + ".joblib")
MODEL_SPECS = {}
for _target in ("coarse", "fine"):
    for _c_tag, _c_name in CLF_TAGS.items():
        for _s_tag, _s in STOP_TAGS.items():
            MODEL_SPECS[f"{_c_tag}_{_target}_{_s_tag}"] = {
                "classifier_name": _c_name, "target": _target, "classifier_tag": _c_tag,
                "stop_tag": _s_tag, "experiment": _s["experiment"],
                "stop_words": _s["stop_words"]}

CLF_LABEL = {"LogisticRegression": "Logistic Regression", "MultinomialNB": "Naive Bayes"}
STOP_LABEL = {"with_stopwords": "With stop words", "no_stopwords": "Without stop words"}
STOP_COLOR = {"with_stopwords": "#2F6DB5", "no_stopwords": "#E08A1E"}
CLF_COLOR = {"LogisticRegression": "#1B7F79", "MultinomialNB": "#7B5EA7"}
DPI = 300

plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titleweight": "bold"})


def show(obj):
    """Display a DataFrame nicely in a notebook, print it in a script."""
    if IN_NOTEBOOK:
        from IPython.display import display
        display(obj)
    else:
        print(obj.to_string() if hasattr(obj, "to_string") else obj)


def finish_figure(fig, path):
    """Save a figure at 300 DPI, show it in notebooks, then close it."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    if IN_NOTEBOOK:
        plt.show()
    plt.close(fig)


def pct(x, digits=2):
    return "n/a" if pd.isna(x) else f"{100 * x:.{digits}f}%"


def pp(x, digits=2):
    return "n/a" if pd.isna(x) else f"{x:+.{digits}f} pp"


def check_environment():
    """Print library versions and warn if scikit-learn differs from 1.6.1."""
    env = {"python": platform.python_version(), "scikit_learn": sklearn.__version__,
           "joblib": joblib.__version__, "numpy": np.__version__,
           "pandas": pd.__version__, "scipy": scipy.__version__,
           "matplotlib": matplotlib.__version__}
    for name, version in env.items():
        print(f"{name:13s}: {version}")
    env["models_saved_with_sklearn"] = EXPECTED_SKLEARN_VERSION
    env["sklearn_version_matches"] = sklearn.__version__ == EXPECTED_SKLEARN_VERSION
    if not env["sklearn_version_matches"]:
        print(f"\nWARNING: models were saved with scikit-learn {EXPECTED_SKLEARN_VERSION} "
              f"but {sklearn.__version__} is installed.\n"
              "Loading usually still works and shows InconsistentVersionWarning. "
              f"For an exact match: pip install scikit-learn=={EXPECTED_SKLEARN_VERSION}")
    return env


# %% CELL 2
def safe_extract_zip(zip_path, dest_dir):
    """Extract a ZIP but refuse any member that would land outside dest_dir."""
    dest_dir = Path(dest_dir).resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.infolist():
            target = (dest_dir / member.filename).resolve()
            if not target.is_relative_to(dest_dir):
                raise ValueError(f"Unsafe path in ZIP: {member.filename}")
        zf.extractall(dest_dir)
    return dest_dir


def find_files(filename, roots):
    found = []
    for root in roots:
        root = Path(root)
        if root.exists():
            found += [p for p in root.rglob(filename) if p.is_file()]
    return sorted(set(found))


def make_output_dirs(output_dir):
    output_dir = Path(output_dir)
    dirs = {
        "root": output_dir,
        "src": output_dir / "src",
        "reports": output_dir / "reports",
        "figures": output_dir / "reports" / "figures" / "evaluation",
        "confusion": output_dir / "reports" / "figures" / "evaluation" / "confusion"
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs

def resolve_inputs(input_dir, extract_dir, test_csv=None, models_dir=None,
                   reports_dir=None, train_csv=None, val_csv=None):
    """Find models, reports and test.csv. ZIP files are extracted only if needed.

    If a file name matches more than one path, all paths are printed and an error
    is raised (nothing is picked silently). Pass explicit paths to resolve it.
    """
    input_dir, extract_dir = Path(input_dir), Path(extract_dir)
    roots = [input_dir, extract_dir]
    model_files = {k: f"{k}.joblib" for k in MODEL_SPECS}
    wanted = list(model_files.values()) + REPORT_FILES + ["test.csv"]

    def search():
        return {name: find_files(name, roots) for name in wanted}

    found = search()
    need_zip = any(not found[f] for f in list(model_files.values()) + REPORT_FILES)
    if need_zip and input_dir.exists():
        zips = [z for z in input_dir.rglob("*.zip")
                if any(w in z.name.lower() for w in ("baseline", "report"))]
        print("ZIP archives found:", [str(z) for z in zips] or "none")
        for z in zips:
            out = safe_extract_zip(z, extract_dir / z.stem)
            print(f"  extracted {z.name} -> {out}")
        found = search()

    paths, missing, ambiguous = {}, [], {}
    explicit = {"test.csv": test_csv}
    for k, fname in model_files.items():
        if models_dir:
            explicit[fname] = Path(models_dir) / fname
    for fname in REPORT_FILES:
        if reports_dir:
            explicit[fname] = Path(reports_dir) / fname
    for name in wanted:
        if explicit.get(name):
            p = Path(explicit[name])
            (paths.__setitem__(name, p) if p.exists() else missing.append(f"{name} ({p})"))
        elif not found[name]:
            missing.append(name)
        elif len(found[name]) > 1:
            ambiguous[name] = found[name]
        else:
            paths[name] = found[name][0]
    if missing or ambiguous:
        for name, plist in ambiguous.items():
            print(f"AMBIGUOUS {name}:")
            for p in plist:
                print("   ", p)
        raise FileNotFoundError(f"Missing: {missing} | Ambiguous: {sorted(ambiguous)}. "
                                "Fix the files or pass explicit paths.")

    notes, optional = [], {}
    for name, explicit_path in (("train.csv", train_csv), ("val.csv", val_csv)):
        if explicit_path:
            optional[name] = Path(explicit_path)
            continue
        hits = find_files(name, [input_dir])
        if len(hits) == 1:
            optional[name] = hits[0]
        elif len(hits) > 1:
            notes.append(f"{name}: several matches {[str(h) for h in hits]} - not used.")
            optional[name] = None
        else:
            notes.append(f"{name}: not found.")
            optional[name] = None

    inputs = {"models": {k: paths[f] for k, f in model_files.items()},
              "reports": {f: paths[f] for f in REPORT_FILES},
              "test_csv": paths["test.csv"],
              "train_csv": optional["train.csv"], "val_csv": optional["val.csv"],
              "notes": notes}
    return inputs


# %% CELL 3
def load_test_dataset(path):
    """Load and validate test.csv. Nothing is dropped; problems raise an error."""
    df = pd.read_csv(path)
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"test.csv is missing required columns: {missing_cols}")
    na_counts = df[REQUIRED_COLUMNS].isna().sum()
    if na_counts.any():
        raise ValueError(f"Missing values found:\n{na_counts[na_counts > 0]}")
    n_empty = int((df[TEXT_COLUMN].astype(str).str.strip() == "").sum())
    if n_empty:
        raise ValueError(f"{n_empty} empty questions found")
    bad_prefix = df["fine"].str.split(":").str[0] != df["coarse"]
    if bad_prefix.any():
        raise ValueError(f"{int(bad_prefix.sum())} rows have a fine label that does not "
                         "match the coarse label")
    df = df.reset_index(drop=True)
    df.insert(0, "sample_id", np.arange(len(df)))     # row position = stable sample id

    dup_mask = df.duplicated(TEXT_COLUMN, keep=False)
    report = {
        "n_rows": int(len(df)), "columns": list(df.columns),
        "n_missing_values": 0, "n_empty_questions": 0,
        "n_duplicate_question_rows": int(dup_mask.sum()),
        "n_coarse_classes": int(df["coarse"].nunique()),
        "n_fine_classes": int(df["fine"].nunique()),
        "coarse_counts": df["coarse"].value_counts().to_dict(),
        "fine_counts": df["fine"].value_counts().to_dict(),
        "coarse_fine_consistent": True,
    }
    unexpected = sorted(set(df["coarse"]) - set(COARSE_ORDER))
    if unexpected:
        raise ValueError(f"Unexpected coarse labels: {unexpected}")
    return df, report


def print_test_report(report):
    print(f"Shape: {report['n_rows']} rows, columns = {report['columns']}")
    print(f"Missing values: {report['n_missing_values']} | empty questions: "
          f"{report['n_empty_questions']} | rows with duplicated question text: "
          f"{report['n_duplicate_question_rows']}")
    print(f"Unique labels: coarse = {report['n_coarse_classes']} (expected 6), "
          f"fine = {report['n_fine_classes']} (max {N_FINE_EXPECTED})")
    print("Coarse and fine labels consistent: yes")
    print("\nCoarse distribution:")
    for k in COARSE_ORDER:
        print(f"  {k:5s} {report['coarse_counts'].get(k, 0):4d}")
    fine = pd.Series(report["fine_counts"]).sort_index()
    print(f"\nFine distribution ({len(fine)} classes present; "
          f"{int((fine < 5).sum())} classes have fewer than 5 samples):")
    print(fine.to_string())


def check_overlap(test_df, train_csv, val_csv):
    """Exact-text overlap between test questions and train/val questions."""
    result = {"performed": False, "details": {}}
    test_q = set(test_df[TEXT_COLUMN])
    for name, path in (("train", train_csv), ("val", val_csv)):
        if path is None:
            print(f"Overlap with {name}: NOT PERFORMED ({name}.csv is not available).")
            result["details"][name] = "not performed: file unavailable"
            continue
        other = pd.read_csv(path)
        if TEXT_COLUMN not in other.columns:
            result["details"][name] = "not performed: no 'question' column"
            continue
        shared = sorted(test_q & set(other[TEXT_COLUMN]))
        result["performed"] = True
        result["details"][name] = {"n_shared": len(shared), "examples": shared[:5]}
        print(f"Overlap with {name}.csv: {len(shared)} shared question(s).")
        for q in shared[:5]:
            print("   ", q)
    return result


# %% CELL 4
def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fingerprint_bundle(bundle):
    """Hash of the fitted state. If it is unchanged later, nothing was refitted."""
    clf = bundle["classifier"]
    weights = clf.coef_ if hasattr(clf, "coef_") else clf.feature_log_prob_
    parts = [len(bundle["word_vectorizer"].vocabulary_),
             len(bundle["char_vectorizer"].vocabulary_),
             float(bundle["word_vectorizer"].idf_.sum()),
             float(bundle["char_vectorizer"].idf_.sum()),
             float(weights.sum()), weights.shape, list(clf.classes_)]
    return hashlib.sha256(repr(parts).encode()).hexdigest()


def validate_bundle(model_name, b):
    spec = MODEL_SPECS[model_name]
    missing = [k for k in EXPECTED_BUNDLE_KEYS if k not in b]
    if missing:
        raise ValueError(f"{model_name}: missing bundle keys {missing}")
    checks = {"target": spec["target"], "classifier_name": spec["classifier_name"],
              "experiment": spec["experiment"], "stop_words": spec["stop_words"]}
    for key, expected in checks.items():
        if b[key] != expected:
            raise ValueError(f"{model_name}: {key} is {b[key]!r}, expected {expected!r}")
    if type(b["classifier"]).__name__ != spec["classifier_name"]:
        raise ValueError(f"{model_name}: classifier object type mismatch")
    for vec in ("word_vectorizer", "char_vectorizer"):
        if not hasattr(b[vec], "vocabulary_"):
            raise ValueError(f"{model_name}: {vec} is not fitted")
    word_stop = b["word_vectorizer"].stop_words
    expected_stop = None if spec["stop_words"] == "none" else spec["stop_words"]
    if word_stop != expected_stop or b["char_vectorizer"].stop_words is not None:
        raise ValueError(f"{model_name}: unexpected stop word configuration")
    if list(b["classes"]) != list(b["classifier"].classes_):
        raise ValueError(f"{model_name}: 'classes' differs from classifier.classes_")
    if spec["target"] == "coarse" and sorted(b["classes"]) != COARSE_ORDER:
        raise ValueError(f"{model_name}: coarse classes are not the 6 expected labels")


def load_bundles(model_paths):
    """Load the eight existing bundles with joblib.load (no new architecture)."""
    bundles, version_warnings = {}, set()
    for name in MODEL_SPECS:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            bundle = joblib.load(model_paths[name])
        version_warnings.update(type(w.message).__name__ for w in caught
                                if "version" in str(w.message).lower())
        validate_bundle(name, bundle)
        bundles[name] = bundle
    return bundles, sorted(version_warnings)


def build_inventory(bundles):
    rows = []
    for name, b in bundles.items():
        hp = b["hyperparameters"]
        rows.append({
            "model_name": name, "classifier": b["classifier_name"], "target": b["target"],
            "experiment": b["experiment"], "stop_words": b["stop_words"],
            "n_classes": len(b["classes"]),
            "n_word_features": len(b["word_vectorizer"].vocabulary_),
            "n_char_features": len(b["char_vectorizer"].vocabulary_),
            "C": hp.get("C"), "alpha": hp.get("alpha"), "min_df": hp.get("min_df"),
            "trained_on": b["trained_on"], "saved_with_sklearn": b["sklearn_version"],
            "validation_accuracy": b["validation_metrics"]["val_accuracy"],
            "validation_macro_f1": b["validation_metrics"]["val_macro_f1"]})
    return pd.DataFrame(rows)


# %% CELL 5
def build_features(bundle, questions):
    """Same steps as the training notebook: transform only, then hstack (CSR)."""
    questions = [str(q) for q in questions]
    return hstack([bundle["word_vectorizer"].transform(questions),
                   bundle["char_vectorizer"].transform(questions)], format="csr")


def predict_questions(bundle, questions):
    """Predict labels for cleaned questions (the 'question' column)."""
    return bundle["classifier"].predict(build_features(bundle, questions))


def predict_with_confidence(bundle, questions):
    """Labels plus max predicted probability (NOT assumed to be calibrated)."""
    X = build_features(bundle, questions)
    clf = bundle["classifier"]
    labels = clf.predict(X)
    if hasattr(clf, "predict_proba"):
        confidence = clf.predict_proba(X).max(axis=1)
    else:
        confidence = np.full(len(labels), np.nan)
    return labels, confidence


def reproduce_validation(bundles, val_csv, tol=1e-9):
    """Optional compatibility check: re-score val.csv and compare to stored metrics."""
    val = pd.read_csv(val_csv)
    rows = []
    for name, b in bundles.items():
        y = val[b["target"]].to_numpy()
        pred = predict_questions(b, val[TEXT_COLUMN])
        acc = float(accuracy_score(y, pred))
        f1 = float(f1_score(y, pred, labels=sorted(set(y)), average="macro", zero_division=0))
        stored = b["validation_metrics"]
        rows.append({"model_name": name, "recomputed_val_accuracy": acc,
                     "stored_val_accuracy": stored["val_accuracy"],
                     "recomputed_val_macro_f1": f1,
                     "stored_val_macro_f1": stored["val_macro_f1"],
                     "matches": abs(acc - stored["val_accuracy"]) < tol
                                and abs(f1 - stored["val_macro_f1"]) < tol})
    return pd.DataFrame(rows)


# %% CELL 6
def compute_metrics(y_true, y_pred, model_labels):
    """Accuracy, Macro-F1 (two conventions) and counts.

    primary  macro-F1: over classes present in the TEST ground truth (same
             convention the training notebook used on validation).
    fixed    macro-F1: over every label the trained model knows (6 or 50).
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    model_labels = sorted(model_labels)
    present = sorted(set(y_true))
    absent = sorted(set(model_labels) - set(present))
    unknown = sorted(set(present) - set(model_labels))
    correct = int((y_true == y_pred).sum())
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=present,
                                   average="macro", zero_division=0)),
        "fixed_label_macro_f1": float(f1_score(y_true, y_pred, labels=model_labels,
                                               average="macro", zero_division=0)),
        "n_scored_classes": len(present), "n_fixed_labels": len(model_labels),
        "n_samples": int(len(y_true)), "correct": correct,
        "incorrect": int(len(y_true) - correct),
        "absent_classes": absent, "unknown_labels": unknown}


def build_per_class_table(results, preds, bundles):
    """Precision / recall / F1 / support per class for every model.

    Classes with support 0 (absent from the test set) get NaN recall and F1.
    """
    frames = []
    for _, r in results.iterrows():
        name = r["model_name"]
        sub = preds[preds["model_name"] == name]
        y_true, y_pred = sub["true_label"].to_numpy(), sub["predicted_label"].to_numpy()
        labels = sorted(set(bundles[name]["classes"]) | set(y_true))
        p, rec, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels,
                                                       zero_division=0)
        df = pd.DataFrame({
            "model_name": name, "classifier": r["classifier"], "target": r["target"],
            "stop_words_setting": r["stop_words_setting"], "class_label": labels,
            "precision": p, "recall": rec, "f1_score": f, "support": s,
            "n_predicted": [int((y_pred == l).sum()) for l in labels]})
        df["present_in_test"] = df["support"] > 0
        absent = df["support"] == 0
        df.loc[absent, ["recall", "f1_score"]] = np.nan
        df.loc[absent & (df["n_predicted"] == 0), "precision"] = np.nan
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


# %% CELL 7
def evaluate_all(test_df, bundles):
    """Evaluate every bundle on the same test rows and keep all predictions."""
    rows, frames = [], []
    questions = test_df[TEXT_COLUMN].tolist()
    for name, b in bundles.items():
        spec = MODEL_SPECS[name]
        y_true = test_df[b["target"]].to_numpy()
        pred, conf = predict_with_confidence(b, questions)
        unseen = sorted(set(pred) - set(b["classes"]))
        if unseen:
            raise ValueError(f"{name}: predicted labels outside its classes: {unseen}")
        m = compute_metrics(y_true, pred, b["classes"])
        vm = b["validation_metrics"]
        rows.append({
            "model_name": name, "classifier": b["classifier_name"], "target": b["target"],
            "experiment": b["experiment"], "stop_words_setting": spec["stop_tag"],
            "test_accuracy": m["accuracy"], "test_macro_f1": m["macro_f1"],
            "fixed_label_macro_f1": m["fixed_label_macro_f1"],
            "n_scored_classes": m["n_scored_classes"], "n_test_samples": m["n_samples"],
            "correct_predictions": m["correct"], "incorrect_predictions": m["incorrect"],
            "validation_accuracy": vm["val_accuracy"],
            "validation_macro_f1": vm["val_macro_f1"],
            "validation_n_scored_classes": vm.get("n_scored_classes"),
            "n_fixed_labels": m["n_fixed_labels"],
            "n_absent_classes": len(m["absent_classes"]),
            "absent_classes": "; ".join(m["absent_classes"]),
            "n_unknown_labels": len(m["unknown_labels"]),
            "unknown_labels": "; ".join(m["unknown_labels"])})
        frames.append(pd.DataFrame({
            "sample_id": test_df["sample_id"].to_numpy(), "model_name": name,
            "true_label": y_true, "predicted_label": pred, "confidence": conf,
            "is_correct": y_true == pred}))
    return pd.DataFrame(rows), pd.concat(frames, ignore_index=True)


def best_by_validation(results):
    """Per target, the model with the highest VALIDATION Macro-F1 (ties: accuracy)."""
    best = {}
    for target, g in results.groupby("target"):
        g = g.sort_values(["validation_macro_f1", "validation_accuracy"], ascending=False)
        best[target] = g.iloc[0]["model_name"]
    return best

# %% CELL 8
def _display_table(df):
    """Percent formatting for display only (CSV files keep full precision)."""
    out = pd.DataFrame({
        "Model": df["model_name"], "Classifier": df["classifier"].map(CLF_LABEL),
        "Target": df["target"], "Stop words": df["stop_words_setting"].map(STOP_LABEL),
        "Accuracy": df["test_accuracy"].map(pct),
        "Macro-F1 (present classes)": df["test_macro_f1"].map(pct),
        "Macro-F1 (fixed labels)": df["fixed_label_macro_f1"].map(pct),
        "Scored classes": df["n_scored_classes"]})
    return out.reset_index(drop=True)


def build_tables(results):
    r = results.copy()
    order = {"coarse": 0, "fine": 1}
    r["_o"] = r["target"].map(order)
    r = r.sort_values(["_o", "classifier", "stop_words_setting"],
                      ascending=[True, True, False]).drop(columns="_o")
    tables = {"all": _display_table(r),
              "coarse": _display_table(r[r["target"] == "coarse"]),
              "fine": _display_table(r[r["target"] == "fine"])}
    rows = []
    for (target, stop), g in r.groupby(["target", "stop_words_setting"]):
        lr = g[g["classifier"] == "LogisticRegression"].iloc[0]
        nb = g[g["classifier"] == "MultinomialNB"].iloc[0]
        rows.append({
            "Target": target, "Stop words": STOP_LABEL[stop],
            "LR accuracy": pct(lr["test_accuracy"]), "NB accuracy": pct(nb["test_accuracy"]),
            "Acc. diff (LR-NB)": pp(100 * (lr["test_accuracy"] - nb["test_accuracy"])),
            "LR Macro-F1": pct(lr["test_macro_f1"]), "NB Macro-F1": pct(nb["test_macro_f1"]),
            "F1 diff (LR-NB)": pp(100 * (lr["test_macro_f1"] - nb["test_macro_f1"]))})
    tables["lr_vs_nb"] = pd.DataFrame(rows)
    rows = []
    for (target, clf), g in r.groupby(["target", "classifier"]):
        a = g[g["stop_words_setting"] == "with_stopwords"].iloc[0]
        b = g[g["stop_words_setting"] == "no_stopwords"].iloc[0]
        rows.append({
            "Target": target, "Classifier": CLF_LABEL[clf],
            "Acc. with": pct(a["test_accuracy"]), "Acc. without": pct(b["test_accuracy"]),
            "Macro-F1 with": pct(a["test_macro_f1"]),
            "Macro-F1 without": pct(b["test_macro_f1"])})
    tables["stopwords_quick"] = pd.DataFrame(rows)
    return tables


# %% CELL 9
QUESTION_WORDS = ["what", "who", "whom", "which", "where", "when", "why", "how",
                  "many", "much", "name"]


def check_stopword_config(bundles, test_df):
    """Read the real stop word settings from the saved vectorizers."""
    vec_rows = []
    for name, b in bundles.items():
        wv, cv = b["word_vectorizer"], b["char_vectorizer"]
        vec_rows.append({"model_name": name, "experiment": b["experiment"],
                         "word_stop_words": wv.stop_words, "word_ngram_range": wv.ngram_range,
                         "char_stop_words": cv.stop_words, "char_analyzer": cv.analyzer,
                         "char_ngram_range": cv.ngram_range})
    a_vocab = bundles["lr_coarse_with_stopwords"]["word_vectorizer"].vocabulary_
    b_vocab = bundles["lr_coarse_no_stopwords"]["word_vectorizer"].vocabulary_
    qw = pd.DataFrame({
        "word": QUESTION_WORDS,
        "in_sklearn_english_list": [w in ENGLISH_STOP_WORDS for w in QUESTION_WORDS],
        "unigram_in_vocab_A": [w in a_vocab for w in QUESTION_WORDS],
        "unigram_in_vocab_B": [w in b_vocab for w in QUESTION_WORDS]})
    first_word = test_df[TEXT_COLUMN].str.split().str[0]
    return {"vectorizers": pd.DataFrame(vec_rows), "question_words": qw,
            "n_stop_words": len(ENGLISH_STOP_WORDS),
            "first_word_removed_share": float(first_word.isin(ENGLISH_STOP_WORDS).mean())}


def compare_stopwords(results, preds):
    """Experiment A (with stop words) versus B (without), per classifier and level."""
    rows = []
    for (clf, target), g in results.groupby(["classifier", "target"]):
        a = g[g["stop_words_setting"] == "with_stopwords"].iloc[0]
        b = g[g["stop_words_setting"] == "no_stopwords"].iloc[0]
        pa = preds[preds["model_name"] == a["model_name"]].set_index("sample_id")["is_correct"]
        pb = preds[preds["model_name"] == b["model_name"]].set_index("sample_id")["is_correct"].loc[pa.index]
        acc_d = 100 * (a["test_accuracy"] - b["test_accuracy"])
        f1_d = 100 * (a["test_macro_f1"] - b["test_macro_f1"])
        if acc_d > 0 and f1_d > 0:
            verdict = "keeping stop words is better on both metrics"
        elif acc_d < 0 and f1_d < 0:
            verdict = "removing stop words is better on both metrics"
        elif acc_d == 0 and f1_d == 0:
            verdict = "no difference"
        else:
            verdict = "mixed: metrics disagree"
        rows.append({
            "classifier": clf, "target": target,
            "test_accuracy_with": a["test_accuracy"], "test_accuracy_without": b["test_accuracy"],
            "accuracy_diff_pp": acc_d,
            "test_macro_f1_with": a["test_macro_f1"], "test_macro_f1_without": b["test_macro_f1"],
            "macro_f1_diff_pp": f1_d,
            "fixed_label_macro_f1_diff_pp": 100 * (a["fixed_label_macro_f1"] - b["fixed_label_macro_f1"]),
            "validation_accuracy_diff_pp": 100 * (a["validation_accuracy"] - b["validation_accuracy"]),
            "validation_macro_f1_diff_pp": 100 * (a["validation_macro_f1"] - b["validation_macro_f1"]),
            "only_with_correct": int((pa & ~pb).sum()),
            "only_without_correct": int((~pa & pb).sum()),
            "verdict": verdict})
    return pd.DataFrame(rows)      # difference = with stop words minus without


# %% CELL 10
def _confusion(preds, model_name, normalize=False):
    sub = preds[preds["model_name"] == model_name]
    outside = set(sub["true_label"]) | set(sub["predicted_label"])
    outside -= set(COARSE_ORDER)
    if outside:
        raise ValueError(f"Labels outside the 6 coarse classes: {sorted(outside)}")
    cm = confusion_matrix(sub["true_label"], sub["predicted_label"], labels=COARSE_ORDER)
    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        cm = np.divide(cm, row_sums, out=np.zeros(cm.shape, dtype=float), where=row_sums > 0)
    return cm


def _draw_confusion(ax, cm, title, normalize):
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1 if normalize else cm.max())
    ax.set_xticks(range(6), COARSE_ORDER)
    ax.set_yticks(range(6), COARSE_ORDER)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title, fontsize=10)
    top = 1 if normalize else cm.max()
    for i in range(6):
        for j in range(6):
            v = cm[i, j]
            text = f"{v:.2f}" if normalize else f"{int(v)}"
            ax.text(j, i, text, ha="center", va="center", fontsize=9,
                    color="white" if v > top * 0.55 else "#222222",
                    fontweight="bold" if i == j else "normal")
    ax.set_xticks(np.arange(-.5, 6, 1), minor=True)
    ax.set_yticks(np.arange(-.5, 6, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1)
    ax.tick_params(which="minor", length=0)
    ax.spines[:].set_visible(False)


def _model_title(results, name):
    r = results.set_index("model_name").loc[name]
    return (f"{CLF_LABEL[r['classifier']]} - {STOP_LABEL[r['stop_words_setting']]}\n"
            f"accuracy {pct(r['test_accuracy'])}")


def plot_coarse_confusions(results, preds, dirs):
    """Raw and row-normalised confusion matrices (single figures + 2x2 grids)."""
    grid_names = [[f"{c}_coarse_{s}" for s in STOP_TAGS] for c in CLF_TAGS]
    matrices = {}
    for normalize, fname in ((False, "coarse_confusion_matrices.png"),
                             (True, "normalized_confusion_matrices.png")):
        fig, axes = plt.subplots(2, 2, figsize=(11, 10), constrained_layout=True)
        for i in range(2):
            for j in range(2):
                name = grid_names[i][j]
                cm = _confusion(preds, name, normalize)
                matrices[(name, normalize)] = cm
                _draw_confusion(axes[i, j], cm, _model_title(results, name), normalize)
        kind = "row-normalised (share of each true class)" if normalize else "raw counts"
        fig.suptitle(f"Coarse classification - test set confusion matrices, {kind}",
                     fontsize=13, fontweight="bold")
        finish_figure(fig, dirs["figures"] / fname)
    for name in [n for row in grid_names for n in row]:          # one file per model
        for normalize in (False, True):
            fig, ax = plt.subplots(figsize=(5.6, 5), constrained_layout=True)
            _draw_confusion(ax, matrices[(name, normalize)], _model_title(results, name), normalize)
            suffix = "normalized" if normalize else "counts"
            finish_figure(fig, dirs["confusion"] / f"{name}_{suffix}.png")
    return matrices


# %% CELL 11
def _grouped_bars(ax, groups, series, colors, title, ylabel):
    """series: {legend label: list of fractions (0-1)}; values drawn above bars."""
    n = len(series)
    width = 0.8 / n
    x = np.arange(len(groups))
    for k, (label, values) in enumerate(series.items()):
        bars = ax.bar(x + (k - (n - 1) / 2) * width, [100 * v for v in values], width,
                      label=label, color=colors[label], edgecolor="white")
        for bar, v in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8,
                    f"{100 * v:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, groups)
    ax.set_ylim(0, 112)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.yaxis.grid(True, alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper center", ncol=n, bbox_to_anchor=(0.5, -0.12))


def _value(results, clf, target, stop, column):
    row = results[(results["classifier"] == clf) & (results["target"] == target)
                  & (results["stop_words_setting"] == stop)]
    return float(row.iloc[0][column])


def plot_performance(results, dirs):
    clfs = list(CLF_LABEL)
    specs = [("coarse", "test_accuracy", "coarse_accuracy.png", "Coarse classification - test accuracy", "Accuracy (%)"),
             ("coarse", "test_macro_f1", "coarse_macro_f1.png", "Coarse classification - test Macro-F1", "Macro-F1 (%)"),
             ("fine", "test_accuracy", "fine_accuracy.png", "Fine classification - test accuracy", "Accuracy (%)"),
             ("fine", "test_macro_f1", "fine_macro_f1.png", "Fine classification - test Macro-F1 (classes present in test)", "Macro-F1 (%)")]
    for target, metric, fname, title, ylabel in specs:
        fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True)
        series = {STOP_LABEL[s]: [_value(results, c, target, s, metric) for c in clfs]
                  for s in STOP_TAGS}
        _grouped_bars(ax, [CLF_LABEL[c] for c in clfs], series,
                      {STOP_LABEL[s]: STOP_COLOR[s] for s in STOP_TAGS}, title, ylabel)
        finish_figure(fig, dirs["figures"] / fname)

    # Logistic Regression versus Naive Bayes
    groups = [f"{t.capitalize()}\n{STOP_LABEL[s].lower()}" for t in ("coarse", "fine") for s in STOP_TAGS]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    for ax, (metric, label) in zip(axes, (("test_accuracy", "Accuracy (%)"), ("test_macro_f1", "Macro-F1 (%)"))):
        series = {CLF_LABEL[c]: [_value(results, c, t, s, metric) for t in ("coarse", "fine") for s in STOP_TAGS]
                  for c in clfs}
        _grouped_bars(ax, groups, series, {CLF_LABEL[c]: CLF_COLOR[c] for c in clfs},
                      f"Logistic Regression vs Naive Bayes - {label.split(' (')[0]}", label)
    finish_figure(fig, dirs["figures"] / "classifier_comparison.png")

    # With versus without stop words
    groups = [f"{CLF_LABEL[c]}\n{t}" for t in ("coarse", "fine") for c in clfs]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    for ax, (metric, label) in zip(axes, (("test_accuracy", "Accuracy (%)"), ("test_macro_f1", "Macro-F1 (%)"))):
        series = {STOP_LABEL[s]: [_value(results, c, t, s, metric) for t in ("coarse", "fine") for c in clfs]
                  for s in STOP_TAGS}
        _grouped_bars(ax, groups, series, {STOP_LABEL[s]: STOP_COLOR[s] for s in STOP_TAGS},
                      f"Stop words experiment - {label.split(' (')[0]}", label)
    finish_figure(fig, dirs["figures"] / "stopwords_comparison.png")


# %% CELL 12
def plot_coarse_f1_per_class(per_class, results, dirs):
    d = per_class[per_class["target"] == "coarse"]
    names = [n for n in MODEL_SPECS if MODEL_SPECS[n]["target"] == "coarse"]
    fig, ax = plt.subplots(figsize=(13, 5.5), constrained_layout=True)
    width = 0.8 / len(names)
    palette = ["#2F6DB5", "#8FB8E8", "#1B7F79", "#8ED1CB"]
    x = np.arange(len(COARSE_ORDER))
    support = d[d["model_name"] == names[0]].set_index("class_label")["support"]
    for k, name in enumerate(names):
        vals = d[d["model_name"] == name].set_index("class_label").loc[COARSE_ORDER, "f1_score"]
        spec = MODEL_SPECS[name]
        label = f"{CLF_LABEL[spec['classifier_name']]} - {STOP_LABEL[spec['stop_tag']].lower()}"
        bars = ax.bar(x + (k - (len(names) - 1) / 2) * width, vals.values, width,
                      label=label, color=palette[k], edgecolor="white")
        for bar, v in zip(bars, vals.values):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x, [f"{c}\n(n={int(support[c])})" for c in COARSE_ORDER])
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("F1-score")
    ax.set_title("Coarse classification - F1-score per class on the test set")
    ax.yaxis.grid(True, alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    finish_figure(fig, dirs["figures"] / "coarse_f1_per_class.png")


def plot_fine_f1_heatmap(per_class, dirs):
    d = per_class[per_class["target"] == "fine"]
    names = [n for n in MODEL_SPECS if MODEL_SPECS[n]["target"] == "fine"]
    labels = sorted(d["class_label"].unique())
    f1 = pd.DataFrame({n: d[d["model_name"] == n].set_index("class_label")["f1_score"]
                       for n in names}).loc[labels]
    support = d[d["model_name"] == names[0]].set_index("class_label")["support"].loc[labels]
    cmap = plt.get_cmap("YlGnBu").copy()
    cmap.set_bad("#d0d0d0")
    fig, ax = plt.subplots(figsize=(8.5, 0.3 * len(labels) + 2.5), constrained_layout=True)
    im = ax.imshow(np.ma.masked_invalid(f1.values), cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(names)), [
        f"{CLF_LABEL[MODEL_SPECS[n]['classifier_name']]}\n{STOP_LABEL[MODEL_SPECS[n]['stop_tag']].lower()}"
        for n in names], fontsize=9)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(labels)), [
        f"{l} (n={int(support[l])})" if support[l] > 0 else f"{l} (absent)" for l in labels],
        fontsize=8)
    for tick, l in zip(ax.get_yticklabels(), labels):
        if support[l] == 0:
            tick.set_color("#777777")
            tick.set_style("italic")
    for i in range(len(labels)):
        for j in range(len(names)):
            v = f1.values[i, j]
            if np.isnan(v):
                ax.text(j, i, "n/a", ha="center", va="center", fontsize=7, color="#555555")
            else:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if v > 0.6 else "#222222")
    ax.spines[:].set_visible(False)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="F1-score")
    ax.set_title("Fine classification - F1-score per class (test set)\n"
                 "grey rows = class absent from the test set, so F1 is undefined",
                 fontsize=10, pad=40)
    finish_figure(fig, dirs["figures"] / "fine_f1_per_class.png")


def class_extremes(per_class, model_name, k=5):
    """Best and worst classes (present in test) for one model, with support."""
    d = per_class[(per_class["model_name"] == model_name) & per_class["present_in_test"]]
    d = d.sort_values(["f1_score", "support"], ascending=[False, False])
    cols = ["class_label", "precision", "recall", "f1_score", "support"]
    return d[cols].head(k).reset_index(drop=True), d[cols].tail(k).iloc[::-1].reset_index(drop=True)


def text_classification_reports(preds, bundles):
    """sklearn text reports (classes present in test) for all eight models."""
    parts = []
    for name in MODEL_SPECS:
        sub = preds[preds["model_name"] == name]
        labels = sorted(set(sub["true_label"]))
        parts.append(f"===== {name} =====\n" + classification_report(
            sub["true_label"], sub["predicted_label"], labels=labels, zero_division=0, digits=4))
    return "\n".join(parts)


# %% CELL 13
def collect_errors(test_df, results, preds):
    """Every wrong prediction of every model (nothing dropped)."""
    meta = results.set_index("model_name")[["classifier", "target", "experiment", "stop_words_setting"]]
    wrong = preds[~preds["is_correct"]].copy()
    n_before = len(wrong)
    wrong = wrong.merge(test_df[["sample_id", "raw_question", "question", "coarse"]],
                        on="sample_id", how="left")
    wrong = wrong.join(meta, on="model_name").rename(columns={"target": "classification_level",
                                                              "coarse": "true_coarse"})
    wrong["predicted_coarse"] = wrong["predicted_label"].str.split(":").str[0]
    wrong["cross_coarse_error"] = wrong["true_coarse"] != wrong["predicted_coarse"]
    wrong["question_length_words"] = wrong["question"].str.split().str.len()
    assert len(wrong) == n_before
    cols = ["sample_id", "raw_question", "question", "model_name", "classifier",
            "classification_level", "experiment", "stop_words_setting", "true_label",
            "predicted_label", "confidence", "true_coarse", "predicted_coarse",
            "cross_coarse_error", "question_length_words"]
    return wrong[cols].reset_index(drop=True)


def confusion_pairs(errors):
    keys = ["model_name", "classifier", "classification_level", "stop_words_setting",
            "true_label", "predicted_label"]
    pairs = errors.groupby(keys).size().reset_index(name="count")
    totals = errors.groupby("model_name").size().rename("model_errors")
    pairs = pairs.join(totals, on="model_name")
    pairs["share_of_model_errors"] = pairs["count"] / pairs["model_errors"]
    return pairs.sort_values(["model_name", "count"], ascending=[True, False]).reset_index(drop=True)


def error_evidence(test_df, results, preds, errors, best):
    """Numbers that support (or do not support) the possible explanations."""
    length = test_df.set_index("sample_id")[TEXT_COLUMN].str.split().str.len()
    out = {}
    for level, name in best.items():
        sub = preds[preds["model_name"] == name]
        wrong_ids = sub.loc[~sub["is_correct"], "sample_id"]
        right_ids = sub.loc[sub["is_correct"], "sample_id"]
        support = sub["true_label"].value_counts()
        rare = sub["true_label"].map(support) < 5
        err_rare = int(rare[~sub["is_correct"]].sum())
        level_models = [n for n in MODEL_SPECS if MODEL_SPECS[n]["target"] == level]
        wrong_counts = (preds[preds["model_name"].isin(level_models)]
                        .assign(w=lambda d: ~d["is_correct"]).groupby("sample_id")["w"].sum())
        e = errors[errors["model_name"] == name]
        out[level] = {
            "model": name, "n_errors": int(len(wrong_ids)),
            "median_words_wrong": float(length.loc[wrong_ids].median()) if len(wrong_ids) else np.nan,
            "median_words_correct": float(length.loc[right_ids].median()),
            "mean_conf_wrong": float(sub.loc[~sub["is_correct"], "confidence"].mean()),
            "mean_conf_correct": float(sub.loc[sub["is_correct"], "confidence"].mean()),
            "errors_in_rare_classes": err_rare, "rare_class_samples": int(rare.sum()),
            "cross_coarse_errors": int(e["cross_coarse_error"].sum()),
            "wrong_in_all_models_of_level": int((wrong_counts == len(level_models)).sum()),
            "n_models_of_level": len(level_models)}
    return out


def show_examples(errors, model_name, n=10):
    """Most confident mistakes of one model (confidence is NOT assumed calibrated)."""
    e = errors[errors["model_name"] == model_name].sort_values("confidence", ascending=False)
    return e[["raw_question", "true_label", "predicted_label", "confidence"]].head(n).reset_index(drop=True)


# %% CELL 14
def load_reports(report_paths):
    with open(report_paths["baseline_summary.json"]) as f:
        summary = json.load(f)
    with open(report_paths["best_baseline_configs.json"]) as f:
        best_cfg = json.load(f)
    tuning = pd.read_csv(report_paths["baseline_tuning_results.csv"])
    return summary, best_cfg, tuning


def build_validation_table(summary, best_cfg, tuning, bundles):
    """Stored validation results, cross-checked against summary, tuning CSV and bundles."""
    kind_tag = {"logreg": "lr", "nb": "nb"}
    rows = []
    for exp_key, targets in best_cfg.items():
        exp_label = exp_key.replace("experiment_", "").split("_")[0]      # "A" or "B"
        stop_tag = next(t for t, v in STOP_TAGS.items() if v["experiment"] == exp_label)
        for target, kinds in targets.items():
            for kind, cfg in kinds.items():
                name = f"{kind_tag[kind]}_{target}_{stop_tag}"
                t = tuning[(tuning["experiment"] == STOP_TAGS[stop_tag]["experiment"])
                           & (tuning["target"] == target) & (tuning["classifier"] == kind)]
                same = t[(t["min_df"] == cfg["min_df"])
                         & (t["C"].fillna(-1) == (cfg["C"] if cfg["C"] is not None else -1))
                         & (t["alpha"].fillna(-1) == (cfg["alpha"] if cfg["alpha"] is not None else -1))]
                s = summary["models"][f"{name}.joblib"]
                bm = bundles[name]["validation_metrics"]
                close = lambda x, y: abs(x - y) < 1e-9
                ok = (len(same) == 1
                      and close(same.iloc[0]["val_macro_f1"], cfg["val_macro_f1"])
                      and close(same.iloc[0]["val_accuracy"], cfg["val_accuracy"])
                      and close(s["val_macro_f1"], cfg["val_macro_f1"])
                      and close(bm["val_macro_f1"], cfg["val_macro_f1"])
                      and close(bm["val_accuracy"], cfg["val_accuracy"]))
                rows.append({
                    "model_name": name, "C": cfg["C"], "alpha": cfg["alpha"], "min_df": cfg["min_df"],
                    "val_accuracy": cfg["val_accuracy"], "val_macro_f1": cfg["val_macro_f1"],
                    "val_n_scored_classes": s.get("n_scored_classes"),
                    "n_configs_in_group": int(len(t)),
                    "group_median_val_macro_f1": float(t["val_macro_f1"].median()),
                    "reports_and_bundle_consistent": bool(ok)})
    return pd.DataFrame(rows)


def compare_validation_test(results, val_table):
    d = results.merge(val_table[["model_name", "val_accuracy", "val_macro_f1", "val_n_scored_classes",
                                 "n_configs_in_group", "group_median_val_macro_f1",
                                 "reports_and_bundle_consistent"]], on="model_name")
    out = pd.DataFrame({
        "model_name": d["model_name"], "classifier": d["classifier"], "target": d["target"],
        "stop_words_setting": d["stop_words_setting"],
        "validation_accuracy": d["val_accuracy"], "test_accuracy": d["test_accuracy"],
        "accuracy_diff_pp": 100 * (d["test_accuracy"] - d["val_accuracy"]),
        "validation_macro_f1": d["val_macro_f1"], "test_macro_f1": d["test_macro_f1"],
        "macro_f1_diff_pp": 100 * (d["test_macro_f1"] - d["val_macro_f1"]),
        "validation_scored_classes": d["val_n_scored_classes"],
        "test_scored_classes": d["n_scored_classes"],
        "test_accuracy_std_error_pp": 100 * np.sqrt(d["test_accuracy"] * (1 - d["test_accuracy"]) / d["n_test_samples"]),
        "n_configs_in_group": d["n_configs_in_group"],
        "reports_and_bundle_consistent": d["reports_and_bundle_consistent"]})
    return out     # differences are test minus validation


# %% CELL 15
def to_jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def save_all_outputs(ctx, dirs):
    """Write every CSV/JSON report (figures are saved by the plotting cells)."""
    rep = dirs["reports"]
    r = ctx["results"]
    r.to_csv(rep / "evaluation_results.csv", index=False)
    r[r["target"] == "coarse"].to_csv(rep / "coarse_results.csv", index=False)
    r[r["target"] == "fine"].to_csv(rep / "fine_results.csv", index=False)
    ctx["stop_df"].to_csv(rep / "stopwords_comparison.csv", index=False)
    ctx["per_class"].to_csv(rep / "classification_reports.csv", index=False)
    (rep / "classification_reports_text.txt").write_text(ctx["text_reports"])
    ctx["preds"].to_csv(rep / "predictions.csv", index=False)
    ctx["errors"].to_csv(rep / "errors.csv", index=False)
    ctx["pairs"].to_csv(rep / "confusion_pairs.csv", index=False)
    ctx["val_cmp"].to_csv(rep / "validation_test_comparison.csv", index=False)
    ctx["inventory"].to_csv(rep / "model_inventory.csv", index=False)
    summary = {
        "note": "Test-set results are descriptive. Models were selected on validation Macro-F1 only.",
        "environment": ctx["env"], "n_test_samples": ctx["test_report"]["n_rows"],
        "test_data_checks": {k: v for k, v in ctx["test_report"].items() if k not in ("columns",)},
        "train_val_overlap": ctx["overlap"],
        "scoring_conventions": {
            "primary_macro_f1": "over classes present in the test ground truth (same as validation convention)",
            "fixed_label_macro_f1": "over all labels known to the trained model (6 coarse / 50 fine)"},
        "best_by_validation_macro_f1": ctx["best"],
        "version_warnings_on_load": ctx.get("version_warnings", []),
        "confidence_note": "confidence = max predict_proba; it is not assumed to be calibrated",
        "results": ctx["results"].to_dict(orient="records"),
        "n_errors_total": int(len(ctx["errors"]))}
    with open(rep / "evaluation_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=to_jsonable)
    return sorted(p.name for p in rep.iterdir())

# %% CELL 17
def md_table(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


def _name(results, model):
    r = results.set_index("model_name").loc[model]
    return f"{CLF_LABEL[r['classifier']]} ({STOP_LABEL[r['stop_words_setting']].lower()})"


def generate_results_section(ctx):
    """Build the Results section from the real computed numbers only."""
    R, tr = ctx["results"], ctx["test_report"]
    stop_df, val_cmp, pc = ctx["stop_df"], ctx["val_cmp"], ctx["per_class"]
    ev, best, cfg = ctx["evidence"], ctx["best"], ctx["stop_config"]
    errors, pairs, preds = ctx["errors"], ctx["pairs"], ctx["preds"]
    n = tr["n_rows"]
    fine_present = tr["n_fine_classes"]
    absent_fine = R[R["target"] == "fine"].iloc[0]["absent_classes"]
    n_absent = int(R[R["target"] == "fine"].iloc[0]["n_absent_classes"])
    se_pp = 100 * 0.5 / np.sqrt(n)
    L = []

    L += ["# Results", "", "## 1. Evaluation Setup", "",
          f"All eight saved baseline models were evaluated on the held-out test set of {n} questions. "
          "The models (Logistic Regression and Multinomial Naive Bayes; coarse and fine targets; "
          "with and without English stop words in the word-level TF-IDF) were loaded from the "
          "existing bundles without retraining, tuning, or refitting any vectorizer; test questions "
          "were only transformed with the vectorizers fitted on the training set. The cleaned "
          "`question` column was used for prediction and `raw_question` was kept for error analysis. "
          f"The test set contains {tr['n_coarse_classes']} coarse classes and {fine_present} of the "
          f"{N_FINE_EXPECTED} fine classes"
          + (f" ({n_absent} fine classes are absent: {absent_fine})." if n_absent else ".")
          + " Hyperparameters and the best configuration of each model had been chosen earlier using "
          "validation Macro-F1 only; the test results below are descriptive comparisons and were not "
          "used for model selection.", ""]
    ov = ctx["overlap"]
    if ov["performed"]:
        parts = [f"{k}: {v['n_shared']} shared question(s)" for k, v in ov["details"].items() if isinstance(v, dict)]
        L += ["A text-overlap check between test and training/validation questions found " + "; ".join(parts) + ".", ""]
    else:
        L += ["The overlap check between test and training/validation questions could not be performed because "
              "train.csv and val.csv were not available in this evaluation run.", ""]

    L += ["## 2. Evaluation Metrics and Scoring Conventions", "",
          "Accuracy is the share of correctly classified questions. Macro-F1 is the unweighted mean of "
          "the per-class F1-scores, so every class counts equally regardless of its size; it is therefore "
          "more sensitive than accuracy to weak performance on rare classes. Two Macro-F1 conventions are "
          "reported. The primary value is computed over the classes present in the test ground truth, "
          "which mirrors the validation convention of the training notebook (46 fine classes were scored "
          "there). The supplementary fixed-label value uses all 6 coarse or all 50 fine labels known to the "
          "model; classes with no test samples then receive an F1 of 0, so this value is mechanically lower "
          "whenever classes are absent and should be read as a supplementary figure only.", ""]

    L += ["## 3. Main Comparison Table", "", md_table(ctx["tables"]["all"]), ""]

    for level, title in (("coarse", "4. Coarse Classification Results"), ("fine", "5. Fine Classification Results")):
        d = R[R["target"] == level].sort_values("test_accuracy", ascending=False)
        top, low = d.iloc[0], d.iloc[-1]
        txt = (f"The highest {level} test accuracy was obtained by {_name(R, top['model_name'])} "
               f"({pct(top['test_accuracy'])}; Macro-F1 {pct(top['test_macro_f1'])}), and the lowest by "
               f"{_name(R, low['model_name'])} ({pct(low['test_accuracy'])}; Macro-F1 {pct(low['test_macro_f1'])}). "
               f"The range across the four models is {100 * (top['test_accuracy'] - low['test_accuracy']):.2f} "
               "percentage points in accuracy. With "
               f"{n} test questions one question is worth {100 / n:.2f} points, and the standard error of an "
               f"accuracy near 50% is about {se_pp:.1f} points, so small gaps should not be over-interpreted.")
        if level == "fine":
            fx = d.iloc[0]
            txt += (f" Fine Macro-F1 is scored over {int(fx['n_scored_classes'])} present classes; the fixed-label "
                    f"value over all {int(fx['n_fixed_labels'])} labels is lower for the best model "
                    f"({pct(fx['fixed_label_macro_f1'])}) because absent classes count as zero. "
                    "Accuracy remains clearly higher than Macro-F1, which indicates uneven performance across "
                    "the many small classes.")
        else:
            counts = tr["coarse_counts"]
            txt += (" The class distribution is uneven (" + ", ".join(f"{k}: {counts.get(k, 0)}" for k in COARSE_ORDER)
                    + "), so Macro-F1 is informative alongside accuracy.")
        L += [f"## {title}", "", txt, "", md_table(ctx["tables"][level]), ""]

    lrnb = ctx["tables"]["lr_vs_nb"]
    wins, diffs = 0, []
    for (t, s), g in R.groupby(["target", "stop_words_setting"]):
        lr = g[g["classifier"] == "LogisticRegression"].iloc[0]
        nbm = g[g["classifier"] == "MultinomialNB"].iloc[0]
        wins += int(lr["test_accuracy"] > nbm["test_accuracy"])
        diffs.append(100 * (lr["test_accuracy"] - nbm["test_accuracy"]))
    L += ["## 6. Logistic Regression versus Naive Bayes", "",
          f"Logistic Regression had higher test accuracy than Naive Bayes in {wins} of the 4 target/stop-word "
          f"configurations (mean accuracy difference {np.mean(diffs):+.2f} points, range "
          f"{min(diffs):+.2f} to {max(diffs):+.2f}). Differences in Macro-F1 are listed below. The two "
          "classifiers were tuned separately and Logistic Regression uses balanced class weights, which can "
          "help small classes; this comparison therefore covers the tuned pipelines, not the algorithms in isolation.",
          "", md_table(lrnb), ""]

    sw_txt = []
    for _, r in stop_df.iterrows():
        sw_txt.append(f"{CLF_LABEL[r['classifier']]} / {r['target']}: accuracy {pp(r['accuracy_diff_pp'])}, "
                      f"Macro-F1 {pp(r['macro_f1_diff_pp'])} when stop words are kept "
                      f"({r['only_with_correct']} questions correct only with stop words, "
                      f"{r['only_without_correct']} only without"
                      + ("; the net difference of "
                         f"{abs(r['only_with_correct'] - r['only_without_correct'])} question(s) is too small to interpret"
                         if abs(r['only_with_correct'] - r['only_without_correct']) <= 3 else "") + ")")
    keep_better = int((stop_df["accuracy_diff_pp"] > 0).sum())
    qw = cfg["question_words"]
    removed = qw[qw["in_sklearn_english_list"] & ~qw["unigram_in_vocab_B"]]["word"].tolist()
    kept = qw[~qw["in_sklearn_english_list"]]["word"].tolist()
    L += ["## 7. Impact of Stop Words", "",
          "Differences are expressed as (with stop words) minus (without stop words): " + "; ".join(sw_txt) + ". "
          f"Keeping stop words gave higher accuracy in {keep_better} of {len(stop_df)} comparisons. ",
          "The saved vectorizers confirm the setting: Experiment B uses `stop_words='english'` on the word-level "
          "TF-IDF only, while the character-level TF-IDF has no stop word filter. Checking the vocabularies, the "
          f"following question words are in scikit-learn's English list and are absent from the Experiment B word "
          f"vocabulary: {', '.join(removed) if removed else 'none'}"
          + (f"; question words not in the list and therefore kept: {', '.join(kept)}." if kept else ".")
          + f" On the test set, {pct(cfg['first_word_removed_share'], 1)} of questions start with a word that is on the list. "
          "Question words such as who, what, where, when and how are strong cues for the answer type "
          "(person, description, location, number), so removing them can discard useful information. Because the "
          "character n-grams still contain these words, the loss is partial, and each experiment also had its own "
          "tuned hyperparameters, so the effect is not isolated perfectly.", ""]

    # confusion matrices
    bc = best["coarse"]
    cm = ctx["matrices"][(bc, False)]
    cmn = ctx["matrices"][(bc, True)]
    recall = {c: cmn[i, i] for i, c in enumerate(COARSE_ORDER)}
    weak = min(recall, key=recall.get)
    off = [(cm[i, j], COARSE_ORDER[i], COARSE_ORDER[j]) for i in range(6) for j in range(6) if i != j]
    off.sort(reverse=True)
    L += ["## 8. Confusion Matrix Interpretation", "",
          "In each coarse confusion matrix (figures `coarse_confusion_matrices.png` and "
          "`normalized_confusion_matrices.png`) rows are true classes and columns are predicted classes. "
          "Diagonal cells are correct predictions; off-diagonal cells show which class was predicted instead. "
          "Row-normalised values give per-class recall.",
          "", f"For {_name(R, bc)}, the model with the highest validation Macro-F1 among coarse models, the class "
          f"with the lowest recall is {weak} ({pct(recall[weak])}). The most frequent confusions are "
          + ", ".join(f"{a} predicted as {b} ({int(v)})" for v, a, b in off[:3] if v > 0) + ".", ""]

    # per-class
    pbc = pc[(pc["model_name"] == bc) & pc["present_in_test"]].sort_values("f1_score")
    bf = best["fine"]
    pbf = pc[(pc["model_name"] == bf) & pc["present_in_test"]].sort_values("f1_score")
    zero = pbf[pbf["f1_score"] == 0]
    low_fmt = lambda d: ", ".join(f"{r.class_label} (F1 {r.f1_score:.2f}, n={int(r.support)})" for r in d.itertuples())
    L += ["## 9. Per-Class Performance", "",
          f"Coarse ({_name(R, bc)}): lowest F1 for {low_fmt(pbc.head(2))}; highest for {low_fmt(pbc.tail(2).iloc[::-1])}. "
          f"Fine ({_name(R, bf)}): the weakest classes are {low_fmt(pbf.head(4))}; the strongest are "
          f"{low_fmt(pbf.tail(3).iloc[::-1])}. {len(zero)} of {len(pbf)} present fine classes have an F1 of 0, "
          f"{int((zero['support'] < 5).sum())} of them with fewer than 5 test samples. "
          "Per-class F1 of classes with very few samples is unstable, because one question changes the score "
          "substantially; the full values and the supports are in `classification_reports.csv`, and absent "
          "classes are shown in grey in `fine_f1_per_class.png`.", ""]

    # error analysis
    tot = R.set_index("model_name")["incorrect_predictions"]
    top_pairs = lambda m: pairs[pairs["model_name"] == m].head(3)
    fmt_pairs = lambda m: ", ".join(f"{r.true_label} -> {r.predicted_label} ({r.count})" for r in top_pairs(m).itertuples())
    ec, ef = ev["coarse"], ev["fine"]
    L += ["## 10. Error Analysis", "",
          f"In total the eight models made {int(tot.sum())} incorrect predictions (all stored in `errors.csv`, "
          f"between {int(tot.min())} and {int(tot.max())} per model). For the best coarse model, {_name(R, bc)}, the most "
          f"frequent confusions are {fmt_pairs(bc)}. For the best fine model, {_name(R, bf)}, they are {fmt_pairs(bf)}.", "",
          "The following are possible explanations, together with the evidence available in this run:",
          f"- Short or context-poor questions: the median length of misclassified questions is "
          f"{ec['median_words_wrong']:.0f} words (coarse) and {ef['median_words_wrong']:.0f} words (fine), versus "
          f"{ec['median_words_correct']:.0f} and {ef['median_words_correct']:.0f} for correctly classified ones.",
          f"- Rare fine classes: {ef['errors_in_rare_classes']} of {ef['n_errors']} fine errors of the best fine model "
          f"belong to classes with fewer than 5 test samples.",
          f"- Similar class meanings: {ef['cross_coarse_errors']} of the best fine model's errors cross a coarse "
          "boundary; the remaining errors stay inside the correct coarse class, i.e. they are confusions between "
          "closely related fine labels.",
          f"- Ambiguity or annotation noise: {ec['wrong_in_all_models_of_level']} test questions are misclassified by all "
          f"{ec['n_models_of_level']} coarse models and {ef['wrong_in_all_models_of_level']} by all "
          f"{ef['n_models_of_level']} fine models; reading these questions in `errors.csv` is the way to check "
          "whether they are genuinely ambiguous.",
          f"- Confidence: the mean maximum predicted probability is {ef['mean_conf_wrong']:.2f} for wrong and "
          f"{ef['mean_conf_correct']:.2f} for correct fine predictions of the best fine model; probabilities were not "
          "calibrated, so they are only a rough indication.",
          "- Loss of informative question words (stop word removal) can explain some differences between experiments; see "
          "the counts in Section 7. This remains a hypothesis unless the affected questions are inspected.", ""]

    # validation vs test
    vt = val_cmp.copy()
    show = pd.DataFrame({
        "Model": vt["model_name"], "Val. accuracy": vt["validation_accuracy"].map(pct),
        "Test accuracy": vt["test_accuracy"].map(pct), "Diff (pp)": vt["accuracy_diff_pp"].map(lambda x: f"{x:+.2f}"),
        "Val. Macro-F1": vt["validation_macro_f1"].map(pct), "Test Macro-F1": vt["test_macro_f1"].map(pct),
        "Diff (pp)  ": vt["macro_f1_diff_pp"].map(lambda x: f"{x:+.2f}"),
        "Classes val/test": vt["validation_scored_classes"].astype(int).astype(str) + "/" + vt["test_scored_classes"].astype(str)})
    lower = int((vt["accuracy_diff_pp"] < 0).sum())
    L += ["## 11. Validation versus Test Comparison", "",
          "Validation values come from the stored training reports and were used for model selection; test values "
          "were computed here. Differences are test minus validation. " + f"Test accuracy is lower than validation "
          f"accuracy for {lower} of {len(vt)} models (mean difference {vt['accuracy_diff_pp'].mean():+.2f} points). ",
          "", md_table(show), "",
          "These gaps do not by themselves show overfitting. Validation (537 questions) and test (" + str(n) +
          " questions) are different samples; the validation scores are the maximum over a grid of tuned "
          "configurations, which gives them a small optimistic bias; and the number of scored fine classes differs "
          "(46 on validation and " + str(int(R[R['target'] == 'fine'].iloc[0]['n_scored_classes'])) +
          " on test), so fine Macro-F1 values are not strictly comparable."
          + (" The largest Macro-F1 differences (" + ", ".join(
              f"{r.model_name}: {r.macro_f1_diff_pp:+.2f} pp" for r in vt[vt['macro_f1_diff_pp'].abs() > 5].itertuples())
             + ") occur where accuracy changed much less, which fits the instability of per-class F1 for classes with few samples.")
          * int((vt['macro_f1_diff_pp'].abs() > 5).any()), ""]

    L += ["## 12. Main Findings and Limitations", "",
          f"- Best coarse model by validation Macro-F1: {_name(R, bc)}; best fine model: {_name(R, bf)}. Their test "
          f"accuracies are {pct(R.set_index('model_name').loc[bc, 'test_accuracy'])} and "
          f"{pct(R.set_index('model_name').loc[bf, 'test_accuracy'])}.",
          f"- Logistic Regression was ahead of Naive Bayes in {wins} of 4 accuracy comparisons.",
          f"- Keeping stop words gave higher accuracy in {keep_better} of {len(stop_df)} comparisons; the question words "
          "who/what/where/when/how are on scikit-learn's stop list, which is consistent with the idea that they are informative.",
          f"- The best fine accuracy ({pct(R[R['target'] == 'fine']['test_accuracy'].max())}) is "
          f"{'below' if R[R['target'] == 'fine']['test_accuracy'].max() < R[R['target'] == 'coarse']['test_accuracy'].max() else 'not below'} "
          f"the best coarse accuracy ({pct(R[R['target'] == 'coarse']['test_accuracy'].max())}), and fine Macro-F1 is lower than fine accuracy for every fine model.",
          "", "Limitations: a single test split of " + str(n) + " questions with no confidence intervals or significance tests; "
          f"{n_absent} fine classes absent from the test set; many fine classes with very few samples; the stop word "
          "comparison mixes the effect of the stop list with separately tuned hyperparameters; error-cause statements "
          "are hypotheses supported only by the counts above; predicted probabilities are not calibrated.", ""]
    return "\n".join(L)


# %% CELL 18
SOURCE_FIT_PATTERN = re.compile(r"\.fit" r"(_transform)?\s*\(")
REQUIRED_CSVS = ["evaluation_results.csv", "coarse_results.csv", "fine_results.csv",
                 "stopwords_comparison.csv", "classification_reports.csv", "predictions.csv",
                 "errors.csv", "confusion_pairs.csv", "validation_test_comparison.csv",
                 "evaluation_summary.json", "results_section.md"]
REQUIRED_FIGURES = ["coarse_confusion_matrices.png", "normalized_confusion_matrices.png",
                    "coarse_accuracy.png", "coarse_macro_f1.png", "fine_accuracy.png",
                    "fine_macro_f1.png", "stopwords_comparison.png", "coarse_f1_per_class.png",
                    "fine_f1_per_class.png"]


def recompute_metrics_manually(preds, model_name, labels):
    """Independent check: accuracy and Macro-F1 from raw counts (no sklearn)."""
    s = preds[preds["model_name"] == model_name]
    t, p = s["true_label"].to_numpy(), s["predicted_label"].to_numpy()
    f1s = []
    for c in labels:
        tp = np.sum((t == c) & (p == c)); fp = np.sum((t != c) & (p == c)); fn = np.sum((t == c) & (p != c))
        f1s.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(t == p)), float(np.mean(f1s))


def run_verification(ctx, dirs, bundles, fingerprints_before, file_hashes_before, model_paths,
                     compare_dir=None):
    checks = []
    add = lambda name, ok, detail="": checks.append({"check": name, "passed": bool(ok), "detail": detail})
    R, preds, test_df = ctx["results"], ctx["preds"], ctx["test_df"]

    add("All eight models evaluated", set(R["model_name"]) == set(MODEL_SPECS) and len(R) == 8,
        f"{len(R)} rows")
    ids = set(test_df["sample_id"])
    same = all(set(g["sample_id"]) == ids and len(g) == len(test_df) for _, g in preds.groupby("model_name"))
    add("All models used the same test samples", same, f"{len(test_df)} samples per model")
    after = {k: fingerprint_bundle(b) for k, b in bundles.items()}
    add("Fitted state of every bundle unchanged (no retraining / refit)", after == fingerprints_before)
    add("Original model files unchanged (SHA-256)",
        all(file_sha256(p) == h for p, h in zip(model_paths, file_hashes_before)))
    script = dirs["src"] / "evaluate.py"
    src_text = script.read_text() if script.exists() else ""
    add("No fit / fit_transform calls in src/evaluate.py", script.exists() and not SOURCE_FIT_PATTERN.search(src_text))

    ok_metrics, worst = True, 0.0
    for _, r in R.iterrows():
        present = sorted(set(preds.loc[preds["model_name"] == r["model_name"], "true_label"]))
        acc, f1 = recompute_metrics_manually(preds, r["model_name"], present)
        worst = max(worst, abs(acc - r["test_accuracy"]), abs(f1 - r["test_macro_f1"]))
        ok_metrics &= abs(acc - r["test_accuracy"]) < 1e-12 and abs(f1 - r["test_macro_f1"]) < 1e-12
        ok_metrics &= r["correct_predictions"] + r["incorrect_predictions"] == r["n_test_samples"]
    add("Accuracy and Macro-F1 match an independent manual calculation", ok_metrics, f"max abs diff {worst:.2e}")

    missing_csv = [f for f in REQUIRED_CSVS if not (dirs["reports"] / f).exists()]
    add("All required report files exist", not missing_csv, f"missing: {missing_csv}")
    missing_png = [f for f in REQUIRED_FIGURES if not (dirs["figures"] / f).exists()]
    add("All required figures exist", not missing_png, f"missing: {missing_png}")
    try:
        from PIL import Image
        dpis = {f: Image.open(dirs["figures"] / f).info.get("dpi", (0, 0))[0] for f in REQUIRED_FIGURES
                if (dirs["figures"] / f).exists()}
        add("Figures saved at about 300 DPI", all(abs(v - 300) < 1 for v in dpis.values()), str(set(round(v) for v in dpis.values())))
    except Exception as exc:
        add("Figures saved at about 300 DPI", False, f"could not read DPI: {exc}")

    err_file = pd.read_csv(dirs["reports"] / "errors.csv") if (dirs["reports"] / "errors.csv").exists() else pd.DataFrame()
    add("errors.csv rows == total incorrect predictions", len(err_file) == int(R["incorrect_predictions"].sum()),
        f"{len(err_file)} vs {int(R['incorrect_predictions'].sum())}")

    if script.exists():
        proc = subprocess.run([sys.executable, str(script), "--help"], capture_output=True, text=True)
        add("src/evaluate.py runs (--help)", proc.returncode == 0)
    else:
        add("src/evaluate.py runs (--help)", False, "file missing")

    rs = dirs["reports"] / "results_section.md"
    text = rs.read_text() if rs.exists() else ""
    uses_real = bool(text) and all(pct(v) in text for v in R["test_accuracy"]) and not re.search(r"TODO|XX\.|TBD", text)
    add("Results section contains the actual test accuracies", uses_real)

    if compare_dir is not None:
        other = Path(compare_dir) / "reports"
        try:
            r2 = pd.read_csv(other / "evaluation_results.csv").set_index("model_name")
            r1 = pd.read_csv(dirs["reports"] / "evaluation_results.csv").set_index("model_name").loc[r2.index]
            num = ["test_accuracy", "test_macro_f1", "fixed_label_macro_f1", "correct_predictions"]
            same_num = np.allclose(r1[num].to_numpy(float), r2[num].to_numpy(float), rtol=0, atol=1e-12)
            p1 = pd.read_csv(dirs["reports"] / "predictions.csv").sort_values(["model_name", "sample_id"]).reset_index(drop=True)
            p2 = pd.read_csv(other / "predictions.csv").sort_values(["model_name", "sample_id"]).reset_index(drop=True)
            same_pred = p1[["model_name", "sample_id", "predicted_label"]].equals(p2[["model_name", "sample_id", "predicted_label"]])
            n_err2 = len(pd.read_csv(other / "errors.csv"))
            add("Standalone script reproduces the notebook results", same_num and same_pred and n_err2 == len(err_file),
                f"metrics equal={same_num}, predictions equal={same_pred}, errors {n_err2} vs {len(err_file)}")
        except Exception as exc:
            add("Standalone script reproduces the notebook results", False, str(exc))
    return pd.DataFrame(checks)


def make_deliverables_zip(dirs, zip_path):
    zip_path = Path(zip_path)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for folder in ("src", "reports"):
            for p in sorted((dirs["root"] / folder).rglob("*")):
                if p.is_file():
                    zf.write(p, p.relative_to(dirs["root"]))
    return zip_path

# %% MAIN
def run_pipeline(input_dir, output_dir, test_csv=None, models_dir=None, reports_dir=None,
                 train_csv=None, val_csv=None):
    """Full evaluation workflow (same functions as the notebook cells)."""
    ctx = {"env": check_environment()}
    dirs = make_output_dirs(output_dir)
    inputs = resolve_inputs(input_dir, dirs["root"] / "extracted", test_csv, models_dir,
                            reports_dir, train_csv, val_csv)
    for note in inputs["notes"]:
        print("NOTE:", note)
    test_df, test_report = load_test_dataset(inputs["test_csv"])
    overlap = check_overlap(test_df, inputs["train_csv"], inputs["val_csv"])
    bundles, version_warnings = load_bundles(inputs["models"])
    model_paths = list(inputs["models"].values())
    hashes = [file_sha256(p) for p in model_paths]
    fingerprints = {k: fingerprint_bundle(b) for k, b in bundles.items()}
    inventory = build_inventory(bundles)
    if inputs["val_csv"] is not None:
        check = reproduce_validation(bundles, inputs["val_csv"])
        print("Validation metrics reproduced for all models:", bool(check["matches"].all()))
    results, preds = evaluate_all(test_df, bundles)
    best = best_by_validation(results)
    tables = build_tables(results)
    stop_config = check_stopword_config(bundles, test_df)
    stop_df = compare_stopwords(results, preds)
    matrices = plot_coarse_confusions(results, preds, dirs)
    plot_performance(results, dirs)
    per_class = build_per_class_table(results, preds, bundles)
    text_reports = text_classification_reports(preds, bundles)
    plot_coarse_f1_per_class(per_class, results, dirs)
    plot_fine_f1_heatmap(per_class, dirs)
    errors = collect_errors(test_df, results, preds)
    pairs = confusion_pairs(errors)
    evidence = error_evidence(test_df, results, preds, errors, best)
    summary, best_cfg, tuning = load_reports(inputs["reports"])
    val_table = build_validation_table(summary, best_cfg, tuning, bundles)
    val_cmp = compare_validation_test(results, val_table)
    ctx.update(dict(test_df=test_df, test_report=test_report, overlap=overlap, results=results,
                    preds=preds, best=best, tables=tables, stop_config=stop_config, stop_df=stop_df,
                    matrices=matrices, per_class=per_class, text_reports=text_reports,
                    errors=errors, pairs=pairs, evidence=evidence, val_cmp=val_cmp,
                    inventory=inventory, version_warnings=version_warnings))
    save_all_outputs(ctx, dirs)
    (dirs["reports"] / "results_section.md").write_text(generate_results_section(ctx))
    print(f"Done. {len(results)} models evaluated, {len(errors)} errors saved to {dirs['reports']}")
    return ctx, dirs


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Evaluate the eight AskSense baseline models on test.csv.")
    p.add_argument("--input-dir", default=".", help="folder searched for models, reports and test.csv")
    p.add_argument("--output-dir", default=".", help="where src/, reports/ and figures/ are written")
    p.add_argument("--test-csv", help="explicit path to test.csv")
    p.add_argument("--models-dir", help="folder that contains the eight .joblib files")
    p.add_argument("--reports-dir", help="folder with baseline_summary.json, best_baseline_configs.json, baseline_tuning_results.csv")
    p.add_argument("--train-csv", help="optional train.csv for the overlap check")
    p.add_argument("--val-csv", help="optional val.csv for the overlap check")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        run_pipeline(args.input_dir, args.output_dir, args.test_csv, args.models_dir,
                     args.reports_dir, args.train_csv, args.val_csv)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
