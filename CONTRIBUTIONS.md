# Who did what

## Phase 1

We did this phase together and split it like this:

- **Noor Attoun:** set up the GitHub repository and README, analysed the label distribution and question length, and drew the pipeline diagram
- **Shahed Alomari:** analysed the vocabulary and the stop words, and calculated and plotted the unigrams, bigrams and trigrams
- **Fatin Jadou:** looked at real examples, checked repeated questions and train–test overlap, and found the encoding issues
- **Duaa Asouly:** loaded the data, ran the basic checks for missing values and invalid labels, and analysed question words

All of us wrote the proposal and prepared the pitch together.

## Phase 2

We split the work in the order of the pipeline, and each part uses the output of the one before it:

* Noor Attoun: data preprocessing (`src/preprocess.py`): removed repeated and near-repeated questions, removed the questions shared with the test set, fixed the encoding and quote problems, and made the train/validation split. Wrote the Preprocessing section and updated the pipeline diagram.
* Fatin Jadou: the classical model (`src/train_baseline.py`): TF-IDF features with Logistic Regression and Naive Bayes, tuned on the validation set only, for the 6 coarse classes and the 50 fine classes, with and without stop words. Wrote the Classical model section and the BERT plan. Also put the four parts together into one project and one report.
* Shahed Alomari: evaluation (`src/evaluate.py`): ran the saved models on the 500 test questions, computed accuracy and Macro-F1, made the confusion matrix and the comparison with and without stop words, and saved `errors.csv`. Wrote the Results section.
* Duaa Asouly: error analysis (`notebooks/05_error_analysis.ipynb`) and the Streamlit app (`app.py`): grouped the mistakes by type and by first word, and built the first version of the app. Wrote the Error analysis section.


## Phase 3

Coming soon.
