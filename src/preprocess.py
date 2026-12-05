"""Clean the TREC data and split it into train, validation and test sets.

Run from the main folder of the repository:
    python src/preprocess.py
"""

import json
import os
import re

import pandas as pd
from sklearn.model_selection import train_test_split

os.makedirs("data/processed", exist_ok=True)
os.makedirs("reports", exist_ok=True)

# 1. Read the raw files
tables = []
for name in ["train_5500.label", "TREC_10.label"]:
    rows = []
    for line in open("data/raw/" + name, encoding="utf-8", errors="replace"):
        line = line.strip()
        if line == "":
            continue
        label, q = line.split(" ", 1)
        coarse = label.split(":")[0]
        rows.append([coarse, label, q])
    tables.append(pd.DataFrame(rows, columns=["coarse", "fine", "raw_question"]))
train, test = tables

info = {}
info["raw_train"] = len(train)
info["raw_test"] = len(test)

# 2. Clean the text: broken character, old quotes, lowercase, extra spaces
for df in [train, test]:
    df["question"] = df["raw_question"].str.replace(r"[^\x00-\x7f]", " ", regex=True)
    df["question"] = df["question"].str.replace("``", '"')
    df["question"] = df["question"].str.replace("''", '"')
    df["question"] = df["question"].str.lower()
    df["question"] = df["question"].str.replace(r"\s+", " ", regex=True)
    df["question"] = df["question"].str.strip()

# 3. Remove repeated questions (also the ones that differ only in case or punctuation)
exact = train.duplicated("raw_question").sum()
n_labels = train.groupby("raw_question")["fine"].nunique()
two_labels = list(n_labels[n_labels > 1].index)

train["key"] = train["question"].str.replace(r"[^a-z0-9 ]", " ", regex=True)
train["key"] = train["key"].str.replace(r"\s+", " ", regex=True)
train["key"] = train["key"].str.strip()

before = len(train)
train = train.drop_duplicates("key", keep="first")
removed = before - len(train)

info["exact_duplicates"] = int(exact)
info["near_duplicates"] = int(removed - exact)
info["questions_with_two_labels"] = two_labels

# 4. Remove training questions that are also in the test set
in_test = train["question"].isin(test["question"])
info["overlap_questions"] = list(train.loc[in_test, "raw_question"])
info["removed_test_overlap"] = int(in_test.sum())
train = train[~in_test]
info["clean_train_total"] = len(train)

# 5. Split into 90% train and 10% validation
tr, val = train_test_split(train, test_size=0.1, stratify=train["fine"], random_state=42)
info["train"] = len(tr)
info["validation"] = len(val)
info["test"] = len(test)

# 6. Save the files
cols = ["question", "coarse", "fine", "raw_question"]
tr[cols].to_csv("data/processed/train.csv", index=False)
val[cols].to_csv("data/processed/val.csv", index=False)
test[cols].to_csv("data/processed/test.csv", index=False)

with open("reports/preprocessing_summary.json", "w") as f:
    json.dump(info, f, indent=2)

print("raw train:", info["raw_train"])
print("exact duplicates removed:", info["exact_duplicates"])
print("near duplicates removed:", info["near_duplicates"])
print("test overlap removed:", info["removed_test_overlap"])
print("clean train:", info["clean_train_total"])
print("train:", info["train"], "| val:", info["validation"], "| test:", info["test"])
