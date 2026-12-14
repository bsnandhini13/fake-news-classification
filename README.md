# TruthLens AI

**TruthLens AI** is an educational fake-news text classification application. It preserves the supplied notebook and extends it into a reproducible ML workflow, FastAPI backend, SQLite prediction history, and responsive React dashboard.

> The model identifies patterns associated with dataset labels. It does not verify facts or establish whether an article is true.

## Current status

- Original notebook preserved byte-for-byte at `ml/notebooks/fake-news-classification.ipynb`.
- Five-algorithm tuning/evaluation workflow, signed word-contribution explanations, API, SQLite, and dashboard implemented.
- The WELFake CSV is not included. No model scores are claimed until you train with the real dataset. Analytics and prediction screens show an unavailable state until then.

## Project layout

```text
backend/                 FastAPI API, SQLAlchemy models, service and tests
data/                    Dataset instructions; local CSV and SQLite DB are ignored
docs/                    Architecture and interview notes
frontend/                React/Vite dashboard and production container config
ml/notebooks/            Preserved source notebook
ml/src/                  Training, comparison and explanation modules
ml/tests/                ML workflow tests
models/                  Generated model and metadata (ignored by Git)
reports/                 Generated evaluation results (ignored by Git)
docker-compose.yml        Local full-stack container setup
```

## 1. Install and train the ML workflow

Use Python 3.10 or newer. Install dependencies from the repository root:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Download WELFake from the [original Kaggle dataset page](https://www.kaggle.com/datasets/saurabhshahane/fake-news-classification), extract it, and put `WELFake_Dataset.csv` in `data/`. See [data/README.md](data/README.md). A custom path can be passed using `python -m ml.src.train --data "C:/path/to/WELFake_Dataset.csv"`.

Train and evaluate:

```powershell
python -m ml.src.train
```

The script first re-runs the notebook baseline with the original 80/20 non-stratified `random_state=42` split and default TF-IDF/Logistic Regression settings. It then compares Logistic Regression, Linear SVM, Multinomial Naive Bayes, Random Forest, and Passive Aggressive (PA-I) using a shared stratified holdout and 3-fold stratified CV on training data. F1 is used for tuning/model selection; accuracy alone does not select the winner. CV vectorization stays inside each pipeline fold to prevent leakage. The comparison vectorizer uses lowercase tokenization, English stopword removal, and unigrams plus bigrams. Lemmatization is omitted to keep the baseline faithful and preserve human-readable tokens; it can be evaluated as a separate experiment.

Generated files:

- `reports/model_comparison.json` and `.csv`: actual holdout metrics and CV scores
- `models/truthlens_model.joblib`: selected fitted pipeline
- `models/model_metadata.json`: model name/version and training configuration

These artifacts are ignored by Git. The report includes accuracy, precision, recall, F1, confusion matrix, classification report, ROC-AUC, and ROC curve points from model scores where available, plus label distribution and data-quality checks. Duplicate records are measured but not silently deleted.

## 2. Start the backend

```powershell
python -m uvicorn backend.app.main:app --reload
```

Open [http://localhost:8000/docs](http://localhost:8000/docs) for Swagger. The API is available at `http://localhost:8000`. If the dataset has not been trained, health/model-info remain available and prediction returns HTTP 503 with a clear explanation.

Key endpoints: `GET /health`, `GET /api/model/info`, `GET /api/model/metrics`, `GET /api/model/comparison`, `POST /api/predict`, `POST /api/predict/batch`, `GET /api/history`, `DELETE /api/history/{id}`, `DELETE /api/history`.

Set local configuration by copying `.env.example` and exporting the variables in your shell. The frontend uses `frontend/.env.example` (`VITE_API_URL`). Article URL extraction accepts only public HTTP(S) URLs, rejects redirects/private addresses, and is best-effort. Publishers can block extraction; paste article text when that happens.

## 3. Start the React dashboard

In another terminal:

```powershell
cd frontend
npm ci
npm run dev
```

Open [http://localhost:5173](http://localhost:5173). Dashboard analytics are loaded from the generated metrics report. Before training, no fabricated metrics or predictions are shown. Features include article text/URL input, prediction explanations, evaluation comparisons, confusion matrix, local history search/deletion, project/about pages, and responsive layouts.

## Run with Docker Compose

After training on the host so model/report artifacts exist:

```powershell
docker compose up --build
```

Open the frontend at `http://localhost:5173` and API docs at `http://localhost:8000/docs`. SQLite data persists in a Docker named volume. Model and report folders are mounted read-only. This is a local demonstration setup, not a deployment claim.

## Tests and build checks

```powershell
python -m pytest ml/tests backend/tests -q
cd frontend
npm ci
npm run build
```

ML and API tests can run without WELFake; the end-to-end model experiment cannot. Tests cover baseline configuration, data validation, metric format, model suite, explanation output, API validation/unavailable-model behavior, and history operations.

## Responsible use and known limits

- This predicts a label learned from WELFake, not objective truth.
- Word contributions describe model behavior, not evidence supporting a claim.
- Model probabilities and decision values are not calibrated confidence.
- History stores submitted text locally in SQLite; use Clear History to remove records.
- URL extraction may fail on publisher restrictions/layouts.
- The data and fitted model are not included in Git. Confirm dataset terms before redistribution.

See [docs/architecture.md](docs/architecture.md) for architecture/data-flow/ER diagrams and [docs/project-notes.md](docs/project-notes.md) for the methodology, limitations, and interview explanation.

## GitHub publishing

Review `git status` and confirm no dataset, SQLite DB, credentials, model binary, or private information is staged. Then create an empty GitHub repository and run:

```powershell
git add .
git commit -m "Build TruthLens AI full-stack ML dashboard"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/truthlens-ai.git
git push -u origin main
```

## Deployment notes

The Dockerfiles provide buildable frontend/API images. For public deployment, build the model from a permitted dataset or host the artifact privately, set `TRUTHLENS_MODEL_PATH`, `TRUTHLENS_METRICS_PATH`, `TRUTHLENS_DATABASE_URL`, and `TRUTHLENS_FRONTEND_ORIGINS`, and use persistent storage. Set HTTPS, resource limits, request logging/retention policies, and an appropriate public CORS origin. The current SQLite setup is for a single-instance demo; use managed storage for multi-instance production. No deployment has been performed.

