# TruthLens AI architecture

```mermaid
flowchart LR
  U[User] --> R[React dashboard]
  R -->|JSON / REST| A[FastAPI]
  A --> S[Prediction service]
  S --> P[TF-IDF + selected classifier]
  S --> E[Word contribution explainer]
  A --> D[(SQLite prediction history)]
  A --> M[Actual metrics report]
  T[WELFake CSV] --> W[Training and CV workflow]
  W --> P
  W --> M
```

## Request flow

1. React sends article text to `POST /api/predict`.
2. FastAPI validates size and input, then passes it to the saved scikit-learn pipeline.
3. The pipeline predicts the class and the explainer calculates signed word-level contributions for supported estimators.
4. FastAPI stores the submitted text, label, model identifier, score and timestamp in SQLite.
5. React shows the prediction, a caution that it is not fact verification, and history.

## Data flow

```mermaid
flowchart TD
  CSV[WELFake CSV] --> V[Validate columns and labels]
  V --> S[Reproduce original baseline split]
  V --> H[Stratified train / holdout split]
  H --> C[Fit TF-IDF and tune candidates inside CV]
  C --> E[Evaluate once on held-out test set]
  E --> J[Save pipeline, metadata and actual metrics]
  J --> API[FastAPI runtime]
```

## SQLite ER diagram

```mermaid
erDiagram
  PREDICTION_HISTORY {
    integer id PK
    text submitted_text
    string predicted_label
    string model_name
    string model_version
    float score
    datetime created_at
  }
```

## Use cases

```mermaid
flowchart LR
  Reader[Reader / reviewer] --> Submit[Submit article text or public URL]
  Reader --> Inspect[Inspect classification and word contributions]
  Reader --> Compare[Review model evaluation]
  Reader --> Browse[Search prediction history]
  Reader --> Remove[Delete one or all history entries]
  Compare --> Metrics[Generated real-data metrics report]
  Submit --> Prediction[FastAPI prediction service]
```

The score field holds either an uncalibrated model probability or a decision score. The API names its type explicitly and does not present it as calibrated confidence.

