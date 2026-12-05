# Results

## 1. Evaluation Setup

All eight saved baseline models were evaluated on the held-out test set of 500 questions. The models (Logistic Regression and Multinomial Naive Bayes; coarse and fine targets; with and without English stop words in the word-level TF-IDF) were loaded from the existing bundles without retraining, tuning, or refitting any vectorizer; test questions were only transformed with the vectorizers fitted on the training set. The cleaned `question` column was used for prediction and `raw_question` was kept for error analysis. The test set contains 6 coarse classes and 42 of the 50 fine classes (8 fine classes are absent: ENTY:cremat; ENTY:letter; ENTY:religion; ENTY:symbol; ENTY:word; NUM:code; NUM:ord; NUM:volsize). Hyperparameters and the best configuration of each model had been chosen earlier using validation Macro-F1 only; the test results below are descriptive comparisons and were not used for model selection.

A text-overlap check between test and training/validation questions found train: 0 shared question(s); val: 0 shared question(s).

## 2. Evaluation Metrics and Scoring Conventions

Accuracy is the share of correctly classified questions. Macro-F1 is the unweighted mean of the per-class F1-scores, so every class counts equally regardless of its size; it is therefore more sensitive than accuracy to weak performance on rare classes. Two Macro-F1 conventions are reported. The primary value is computed over the classes present in the test ground truth, which mirrors the validation convention of the training notebook (46 fine classes were scored there). The supplementary fixed-label value uses all 6 coarse or all 50 fine labels known to the model; classes with no test samples then receive an F1 of 0, so this value is mechanically lower whenever classes are absent and should be read as a supplementary figure only.

## 3. Main Comparison Table

| Model | Classifier | Target | Stop words | Accuracy | Macro-F1 (present classes) | Macro-F1 (fixed labels) | Scored classes |
|---|---|---|---|---|---|---|---|
| lr_coarse_with_stopwords | Logistic Regression | coarse | With stop words | 89.00% | 87.89% | 87.89% | 6 |
| lr_coarse_no_stopwords | Logistic Regression | coarse | Without stop words | 85.40% | 84.95% | 84.95% | 6 |
| nb_coarse_with_stopwords | Naive Bayes | coarse | With stop words | 83.20% | 83.39% | 83.39% | 6 |
| nb_coarse_no_stopwords | Naive Bayes | coarse | Without stop words | 72.80% | 75.24% | 75.24% | 6 |
| lr_fine_with_stopwords | Logistic Regression | fine | With stop words | 80.60% | 70.91% | 59.57% | 42 |
| lr_fine_no_stopwords | Logistic Regression | fine | Without stop words | 80.80% | 71.74% | 60.26% | 42 |
| nb_fine_with_stopwords | Naive Bayes | fine | With stop words | 72.80% | 53.50% | 44.94% | 42 |
| nb_fine_no_stopwords | Naive Bayes | fine | Without stop words | 60.00% | 44.48% | 37.36% | 42 |

## 4. Coarse Classification Results

The highest coarse test accuracy was obtained by Logistic Regression (with stop words) (89.00%; Macro-F1 87.89%), and the lowest by Naive Bayes (without stop words) (72.80%; Macro-F1 75.24%). The range across the four models is 16.20 percentage points in accuracy. With 500 test questions one question is worth 0.20 points, and the standard error of an accuracy near 50% is about 2.2 points, so small gaps should not be over-interpreted. The class distribution is uneven (ABBR: 9, DESC: 138, ENTY: 94, HUM: 65, LOC: 81, NUM: 113), so Macro-F1 is informative alongside accuracy.

| Model | Classifier | Target | Stop words | Accuracy | Macro-F1 (present classes) | Macro-F1 (fixed labels) | Scored classes |
|---|---|---|---|---|---|---|---|
| lr_coarse_with_stopwords | Logistic Regression | coarse | With stop words | 89.00% | 87.89% | 87.89% | 6 |
| lr_coarse_no_stopwords | Logistic Regression | coarse | Without stop words | 85.40% | 84.95% | 84.95% | 6 |
| nb_coarse_with_stopwords | Naive Bayes | coarse | With stop words | 83.20% | 83.39% | 83.39% | 6 |
| nb_coarse_no_stopwords | Naive Bayes | coarse | Without stop words | 72.80% | 75.24% | 75.24% | 6 |

## 5. Fine Classification Results

The highest fine test accuracy was obtained by Logistic Regression (without stop words) (80.80%; Macro-F1 71.74%), and the lowest by Naive Bayes (without stop words) (60.00%; Macro-F1 44.48%). The range across the four models is 20.80 percentage points in accuracy. With 500 test questions one question is worth 0.20 points, and the standard error of an accuracy near 50% is about 2.2 points, so small gaps should not be over-interpreted. Fine Macro-F1 is scored over 42 present classes; the fixed-label value over all 50 labels is lower for the best model (60.26%) because absent classes count as zero. Accuracy remains clearly higher than Macro-F1, which indicates uneven performance across the many small classes.

| Model | Classifier | Target | Stop words | Accuracy | Macro-F1 (present classes) | Macro-F1 (fixed labels) | Scored classes |
|---|---|---|---|---|---|---|---|
| lr_fine_with_stopwords | Logistic Regression | fine | With stop words | 80.60% | 70.91% | 59.57% | 42 |
| lr_fine_no_stopwords | Logistic Regression | fine | Without stop words | 80.80% | 71.74% | 60.26% | 42 |
| nb_fine_with_stopwords | Naive Bayes | fine | With stop words | 72.80% | 53.50% | 44.94% | 42 |
| nb_fine_no_stopwords | Naive Bayes | fine | Without stop words | 60.00% | 44.48% | 37.36% | 42 |

## 6. Logistic Regression versus Naive Bayes

Logistic Regression had higher test accuracy than Naive Bayes in 4 of the 4 target/stop-word configurations (mean accuracy difference +11.75 points, range +5.80 to +20.80). Differences in Macro-F1 are listed below. The two classifiers were tuned separately and Logistic Regression uses balanced class weights, which can help small classes; this comparison therefore covers the tuned pipelines, not the algorithms in isolation.

| Target | Stop words | LR accuracy | NB accuracy | Acc. diff (LR-NB) | LR Macro-F1 | NB Macro-F1 | F1 diff (LR-NB) |
|---|---|---|---|---|---|---|---|
| coarse | Without stop words | 85.40% | 72.80% | +12.60 pp | 84.95% | 75.24% | +9.72 pp |
| coarse | With stop words | 89.00% | 83.20% | +5.80 pp | 87.89% | 83.39% | +4.50 pp |
| fine | Without stop words | 80.80% | 60.00% | +20.80 pp | 71.74% | 44.48% | +27.26 pp |
| fine | With stop words | 80.60% | 72.80% | +7.80 pp | 70.91% | 53.50% | +17.41 pp |

## 7. Impact of Stop Words

Differences are expressed as (with stop words) minus (without stop words): Logistic Regression / coarse: accuracy +3.60 pp, Macro-F1 +2.93 pp when stop words are kept (30 questions correct only with stop words, 12 only without); Logistic Regression / fine: accuracy -0.20 pp, Macro-F1 -0.83 pp when stop words are kept (16 questions correct only with stop words, 17 only without; the net difference of 1 question(s) is too small to interpret); Naive Bayes / coarse: accuracy +10.40 pp, Macro-F1 +8.15 pp when stop words are kept (61 questions correct only with stop words, 9 only without); Naive Bayes / fine: accuracy +12.80 pp, Macro-F1 +9.02 pp when stop words are kept (67 questions correct only with stop words, 3 only without). Keeping stop words gave higher accuracy in 3 of 4 comparisons. 
The saved vectorizers confirm the setting: Experiment B uses `stop_words='english'` on the word-level TF-IDF only, while the character-level TF-IDF has no stop word filter. Checking the vocabularies, the following question words are in scikit-learn's English list and are absent from the Experiment B word vocabulary: what, who, whom, which, where, when, why, how, many, much, name. On the test set, 99.0% of questions start with a word that is on the list. Question words such as who, what, where, when and how are strong cues for the answer type (person, description, location, number), so removing them can discard useful information. Because the character n-grams still contain these words, the loss is partial, and each experiment also had its own tuned hyperparameters, so the effect is not isolated perfectly.

## 8. Confusion Matrix Interpretation

In each coarse confusion matrix (figures `coarse_confusion_matrices.png` and `normalized_confusion_matrices.png`) rows are true classes and columns are predicted classes. Diagonal cells are correct predictions; off-diagonal cells show which class was predicted instead. Row-normalised values give per-class recall.

For Logistic Regression (with stop words), the model with the highest validation Macro-F1 among coarse models, the class with the lowest recall is ENTY (71.28%). The most frequent confusions are ENTY predicted as DESC (10), ENTY predicted as LOC (8), ENTY predicted as HUM (8).

## 9. Per-Class Performance

Coarse (Logistic Regression (with stop words)): lowest F1 for ENTY (F1 0.77, n=94), ABBR (F1 0.84, n=9); highest for NUM (F1 0.94, n=113), DESC (F1 0.92, n=138). Fine (Logistic Regression (with stop words)): the weakest classes are HUM:title (F1 0.00, n=1), ENTY:product (F1 0.00, n=4), ENTY:other (F1 0.25, n=12), ENTY:animal (F1 0.40, n=16); the strongest are NUM:weight (F1 1.00, n=4), LOC:country (F1 1.00, n=3), ABBR:abb (F1 1.00, n=1). 2 of 42 present fine classes have an F1 of 0, 2 of them with fewer than 5 test samples. Per-class F1 of classes with very few samples is unstable, because one question changes the score substantially; the full values and the supports are in `classification_reports.csv`, and absent classes are shown in grey in `fine_f1_per_class.png`.

## 10. Error Analysis

In total the eight models made 877 incorrect predictions (all stored in `errors.csv`, between 55 and 200 per model). For the best coarse model, Logistic Regression (with stop words), the most frequent confusions are ENTY -> DESC (10), ENTY -> HUM (8), ENTY -> LOC (8). For the best fine model, Logistic Regression (with stop words), they are ENTY:animal -> ENTY:termeq (6), ENTY:substance -> ENTY:other (6), ENTY:animal -> LOC:state (4).

The following are possible explanations, together with the evidence available in this run:
- Short or context-poor questions: the median length of misclassified questions is 8 words (coarse) and 8 words (fine), versus 7 and 7 for correctly classified ones.
- Rare fine classes: 13 of 97 fine errors of the best fine model belong to classes with fewer than 5 test samples.
- Similar class meanings: 63 of the best fine model's errors cross a coarse boundary; the remaining errors stay inside the correct coarse class, i.e. they are confusions between closely related fine labels.
- Ambiguity or annotation noise: 34 test questions are misclassified by all 4 coarse models and 74 by all 4 fine models; reading these questions in `errors.csv` is the way to check whether they are genuinely ambiguous.
- Confidence: the mean maximum predicted probability is 0.34 for wrong and 0.82 for correct fine predictions of the best fine model; probabilities were not calibrated, so they are only a rough indication.
- Loss of informative question words (stop word removal) can explain some differences between experiments; see the counts in Section 7. This remains a hypothesis unless the affected questions are inspected.

## 11. Validation versus Test Comparison

Validation values come from the stored training reports and were used for model selection; test values were computed here. Differences are test minus validation. Test accuracy is lower than validation accuracy for 6 of 8 models (mean difference -0.67 points). 

| Model | Val. accuracy | Test accuracy | Diff (pp) | Val. Macro-F1 | Test Macro-F1 | Diff (pp)   | Classes val/test |
|---|---|---|---|---|---|---|---|
| lr_coarse_with_stopwords | 90.13% | 89.00% | -1.13 | 88.75% | 87.89% | -0.86 | 6/6 |
| lr_coarse_no_stopwords | 86.96% | 85.40% | -1.56 | 85.51% | 84.95% | -0.55 | 6/6 |
| nb_coarse_with_stopwords | 83.99% | 83.20% | -0.79 | 82.57% | 83.39% | +0.82 | 6/6 |
| nb_coarse_no_stopwords | 73.93% | 72.80% | -1.13 | 74.13% | 75.24% | +1.11 | 6/6 |
| lr_fine_with_stopwords | 82.87% | 80.60% | -2.27 | 73.04% | 70.91% | -2.13 | 46/42 |
| lr_fine_no_stopwords | 78.40% | 80.80% | +2.40 | 69.96% | 71.74% | +1.78 | 46/42 |
| nb_fine_with_stopwords | 72.07% | 72.80% | +0.73 | 60.78% | 53.50% | -7.28 | 46/42 |
| nb_fine_no_stopwords | 61.64% | 60.00% | -1.64 | 50.59% | 44.48% | -6.11 | 46/42 |

These gaps do not by themselves show overfitting. Validation (537 questions) and test (500 questions) are different samples; the validation scores are the maximum over a grid of tuned configurations, which gives them a small optimistic bias; and the number of scored fine classes differs (46 on validation and 42 on test), so fine Macro-F1 values are not strictly comparable. The largest Macro-F1 differences (nb_fine_with_stopwords: -7.28 pp, nb_fine_no_stopwords: -6.11 pp) occur where accuracy changed much less, which fits the instability of per-class F1 for classes with few samples.

## 12. Main Findings and Limitations

- Best coarse model by validation Macro-F1: Logistic Regression (with stop words); best fine model: Logistic Regression (with stop words). Their test accuracies are 89.00% and 80.60%.
- Logistic Regression was ahead of Naive Bayes in 4 of 4 accuracy comparisons.
- Keeping stop words gave higher accuracy in 3 of 4 comparisons; the question words who/what/where/when/how are on scikit-learn's stop list, which is consistent with the idea that they are informative.
- The best fine accuracy (80.80%) is below the best coarse accuracy (89.00%), and fine Macro-F1 is lower than fine accuracy for every fine model.

Limitations: a single test split of 500 questions with no confidence intervals or significance tests; 8 fine classes absent from the test set; many fine classes with very few samples; the stop word comparison mixes the effect of the stop list with separately tuned hyperparameters; error-cause statements are hypotheses supported only by the counts above; predicted probabilities are not calibrated.
