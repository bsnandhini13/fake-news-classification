# Project notes and interview guide

## Problem statement

Online readers encounter news with uncertain provenance. This project demonstrates how text classification can identify language patterns associated with labels in a dataset, while making the model's influential terms visible for review.

## Objective

Preserve and measure the original TF-IDF plus Logistic Regression baseline, compare it fairly with four other suitable linear/tree/text classifiers, and serve the selected pipeline through a tested API and responsive dashboard.

## Existing and proposed systems

The starting point is a notebook that loads WELFake on Kaggle, joins title and article body, vectorizes with TF-IDF, trains Logistic Regression and reports accuracy. The extended system adds reproducible comparison and cross-validation, persisted model artifacts, signed feature explanations, FastAPI, SQLite, and React analytics/history screens.

## ML methodology

- Baseline: the notebook's default TF-IDF and default Logistic Regression with its `random_state=42`, 80/20 non-stratified split.
- Comparison: shared stratified 80/20 holdout, 3-fold shuffled StratifiedKFold on training data, F1 selection, and a single holdout evaluation.
- Candidates: Logistic Regression, Linear SVM, Multinomial Naive Bayes, Random Forest, Passive Aggressive (PA-I via SGD's passive-aggressive learning rate).
- The comparison TF-IDF handles lowercase normalization/tokenization/English stopwords and uses unigrams plus bigrams. Lemmatization is not applied because it would change the original baseline representation and can obscure the exact word form shown by explanations; it is a separate experiment rather than a hidden preprocessing change.
- Preprocessing is held inside each fitted pipeline, so vectorization is learned on each training fold and does not leak test text.
- Confusion matrices use label order 0=Fake, 1=Real. ROC-AUC uses probabilities or decision values; it is omitted if no such score is available.
- Duplicate rows are reported but not silently dropped; changing that policy could change the baseline result.

## Evaluation results

No results are published in this repository until the real WELFake CSV is supplied and the workflow completes. The original notebook reports approximately 94.8% accuracy, but this remains unverified in the current environment. The UI reads only generated experiment reports and displays an unavailable state otherwise.

## Limitations

The target is a dataset label, not independently established truth. Language, topic and source distribution can create spurious correlations. A contribution explains a model decision, not whether a claim is true. Scores are not calibrated confidence. Article URL extraction is best-effort and may fail or be blocked. Local SQLite history stores article text until cleared.

## Interview explanation

"I preserved the original notebook and reproduced its exact baseline split first. For comparison, I use one stratified holdout and tune five algorithms with cross-validation only on the training portion. TF-IDF and the classifier stay together in a scikit-learn Pipeline, which prevents vocabulary leakage. The selected model is saved with Joblib. FastAPI validates requests, returns a label and influential terms, and writes a local history row to SQLite. React fetches real metrics from the API and does not invent scores when training hasn't run. The model predicts dataset-style language, so I describe it as a classifier rather than a fact checker."

## Academic abstract and future enhancements

TruthLens AI is an educational full-stack fake-news text classification system using TF-IDF, classical machine learning, feature contributions, REST APIs and a browser dashboard. Future work can include verified temporal and source-based datasets, calibration assessment, drift monitoring, human-reviewed explanations, and deployment with access controls and managed artifact storage.

