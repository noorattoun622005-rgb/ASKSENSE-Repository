"""Compare the classical model and BERT on the same 500 test questions.

Both models are only loaded and used for prediction: nothing is trained here.
The classical model is the best baseline chosen in Milestone 2
(TF-IDF + Logistic Regression, with stop words).

Run from the main folder of the repository:
    python src/compare_models.py

Outputs:
    reports/comparison_results.csv        accuracy and macro-F1 of both models, coarse and fine
    reports/comparison_per_class.csv      F1 of every class for both models
    reports/test_predictions.csv          every test question with both predictions (used for error analysis)
    reports/figures/fig9_model_comparison.png
    reports/figures/fig10_confusion_lr_vs_bert.png
    reports/figures/fig11_per_class_f1_coarse.png
"""

import math
import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.sparse import hstack
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

COARSE = ["ABBR", "DESC", "ENTY", "HUM", "LOC", "NUM"]
NAVY, BLUE = "#23407a", "#7dbbe8"
FIG_DIR = "reports/figures"


def lr_predict(target, questions):
    """Predict with the saved Logistic Regression bundle; return labels and confidence."""
    b = joblib.load(f"models/lr_{target}_with_stopwords.joblib")
    X = hstack([b["word_vectorizer"].transform(questions), b["char_vectorizer"].transform(questions)], format="csr")
    proba = b["classifier"].predict_proba(X)
    return b["classifier"].classes_[proba.argmax(1)], proba.max(1)


def bert_predict(target, questions, batch_size=64):
    """Predict with the fine-tuned BERT model; return labels and confidence (softmax)."""
    path = f"models/bert_{target}"
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path).eval()
    labels, conf = [], []
    with torch.no_grad():
        for i in range(0, len(questions), batch_size):
            enc = tok(list(questions[i:i + batch_size]), padding=True, truncation=True, max_length=64, return_tensors="pt")
            p = torch.softmax(model(**enc).logits, dim=1)
            labels += [model.config.id2label[j] for j in p.argmax(1).tolist()]
            conf += p.max(1).values.tolist()
    return np.array(labels), np.array(conf)


def mcnemar_p(a_right, b_right):
    """Exact McNemar test: is the difference between the two models bigger than chance?"""
    b = int((a_right & ~b_right).sum())   # only model A right
    c = int((~a_right & b_right).sum())   # only model B right
    n = b + c
    if n == 0:
        return b, c, 1.0
    k = min(b, c)
    p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return b, c, min(p, 1.0)


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    test = pd.read_csv("data/processed/test.csv")
    q = test["question"].tolist()

    results, per_class, preds = [], [], pd.DataFrame({"sample_id": range(len(test)), "raw_question": test["raw_question"]})
    for target in ["coarse", "fine"]:
        y = test[target].to_numpy()
        present = sorted(set(y))
        lr_y, lr_c = lr_predict(target, q)
        bt_y, bt_c = bert_predict(target, q)
        preds[f"true_{target}"] = y
        preds[f"lr_{target}"], preds[f"lr_{target}_conf"] = lr_y, lr_c.round(4)
        preds[f"bert_{target}"], preds[f"bert_{target}_conf"] = bt_y, bt_c.round(4)

        only_lr, only_bert, p = mcnemar_p(lr_y == y, bt_y == y)
        for name, pred in [("Logistic Regression", lr_y), ("BERT", bt_y)]:
            results.append({"target": target, "model": name,
                            "accuracy": accuracy_score(y, pred),
                            "macro_f1": f1_score(y, pred, labels=present, average="macro", zero_division=0),
                            "errors": int((pred != y).sum())})
        results.append({"target": target, "model": "McNemar test",
                        "accuracy": np.nan, "macro_f1": np.nan, "errors": np.nan,
                        "only_lr_right": only_lr, "only_bert_right": only_bert, "p_value": p})

        f_lr = f1_score(y, lr_y, labels=present, average=None, zero_division=0)
        f_bt = f1_score(y, bt_y, labels=present, average=None, zero_division=0)
        for lab, a, b_ in zip(present, f_lr, f_bt):
            per_class.append({"target": target, "class": lab, "support": int((y == lab).sum()),
                              "lr_f1": a, "bert_f1": b_, "difference": b_ - a})

    res = pd.DataFrame(results)
    res.to_csv("reports/comparison_results.csv", index=False)
    pc = pd.DataFrame(per_class)
    pc.to_csv("reports/comparison_per_class.csv", index=False)
    preds.to_csv("reports/test_predictions.csv", index=False)
    print(res.to_string(index=False))

    # Figure 9: accuracy and macro-F1 of both models
    scores = res[res["model"] != "McNemar test"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric, title in zip(axes, ["accuracy", "macro_f1"], ["Accuracy", "Macro-F1"]):
        x = np.arange(2)
        for i, (name, color) in enumerate([("Logistic Regression", BLUE), ("BERT", NAVY)]):
            vals = [100 * scores[(scores.model == name) & (scores.target == t)][metric].iloc[0] for t in ["coarse", "fine"]]
            bars = ax.bar(x + (i - 0.5) * 0.38, vals, 0.38, label=name, color=color)
            ax.bar_label(bars, fmt="%.1f", fontsize=9)
        ax.set_xticks(x, ["Coarse (6)", "Fine (50)"])
        ax.set_ylim(0, 105)
        ax.set_title(f"Test {title} (%)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, loc="lower left")
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/fig9_model_comparison.png", dpi=200)
    plt.close()

    # Figure 10: coarse confusion matrices side by side
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    for ax, col, name in zip(axes, ["lr_coarse", "bert_coarse"], ["Logistic Regression", "BERT"]):
        cm = confusion_matrix(preds["true_coarse"], preds[col], labels=COARSE)
        ax.imshow(cm, cmap="Blues")
        for i in range(6):
            for j in range(6):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=9,
                        color="white" if cm[i, j] > cm.max() * 0.55 else "#222222")
        acc = 100 * (preds[col] == preds["true_coarse"]).mean()
        ax.set_title(f"{name} (accuracy {acc:.1f}%)")
        ax.set_xticks(range(6), COARSE)
        ax.set_yticks(range(6), COARSE)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/fig10_confusion_lr_vs_bert.png", dpi=200)
    plt.close()

    # Figure 11: F1 per coarse class
    c = pc[pc.target == "coarse"].set_index("class").loc[COARSE]
    x = np.arange(6)
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.bar(x - 0.19, c["lr_f1"], 0.38, label="Logistic Regression", color=BLUE)
    ax.bar(x + 0.19, c["bert_f1"], 0.38, label="BERT", color=NAVY)
    ax.set_xticks(x, [f"{k}\n(n={n})" for k, n in zip(COARSE, c["support"])])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("F1")
    ax.set_title("F1 per coarse class on the test set")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/fig11_per_class_f1_coarse.png", dpi=200)
    plt.close()
    print("saved reports and figures")


if __name__ == "__main__":
    main()
