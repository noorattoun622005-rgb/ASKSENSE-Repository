# Data

We use the **TREC Question Classification** dataset (Li & Roth, 2002).

- Original page: https://cogcomp.seas.upenn.edu/Data/QA/QC/
- Also on Hugging Face: https://huggingface.co/datasets/CogComp/trec
- Paper: Li, X., & Roth, D. (2002). Learning Question Classifiers. COLING 2002. https://aclanthology.org/C02-1150/

## Files

| File | Questions | What we use it for |
|---|---|---|
| `raw/train_5500.label` | 5,452 | training (10% of it for validation) |
| `raw/TREC_10.label` | 500 | testing, only at the end |

Every line looks like `NUM:date When did the Titanic sink ?`. The part before the colon is the main class (6 classes), and the whole label is the detailed label (50 labels).

## License

CogComp shares the data for free for research and teaching. The Hugging Face page says the license is "unknown", so we cite the authors and only use it for our course project.

## Downloading it again

The files are already in `raw/`. To download them again from the original page:

```bash
python src/download_data.py
```

`processed/` will have the cleaned data and our train/validation/test split after phase 2.

## Privacy

These are general-knowledge questions. Some mention famous people, but there are no private names, emails or phone numbers.
