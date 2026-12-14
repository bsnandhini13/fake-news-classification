import logging
from datetime import timezone

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from .config import FRONTEND_ORIGINS
from .database import Base, engine, get_db
from .models import PredictionHistory
from .schemas import BatchPredictRequest, PredictRequest
from .service import extract_article, load_artifact, prediction, read_metrics

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("truthlens")
Base.metadata.create_all(bind=engine)

app = FastAPI(title="TruthLens AI API", version="1.0.0", description="News text classification with transparent model limitations.")
app.add_middleware(CORSMiddleware, allow_origins=[origin.strip() for origin in FRONTEND_ORIGINS if origin.strip()], allow_methods=["GET", "POST", "DELETE"], allow_headers=["Content-Type"])


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": load_artifact() is not None}


@app.get("/api/model/info")
def model_info():
    artifact = load_artifact()
    metrics = read_metrics()
    if artifact is None:
        return {"available": False, "model_name": None, "model_version": None, "dataset": None, "notice": "Train on the WELFake dataset to enable predictions."}
    return {"available": True, "model_name": artifact.get("model_name"), "model_version": "1.0.0", "dataset": metrics.get("dataset") if metrics else None, "rows": metrics.get("rows") if metrics else None}


@app.get("/api/model/metrics")
def model_metrics():
    metrics = read_metrics()
    if metrics is None:
        return {"available": False, "message": "Metrics appear after training with the real dataset."}
    return {"available": True, "baseline": metrics.get("baseline"), "selected_model": metrics.get("selected_model"), "models": metrics.get("models"), "dataset": metrics.get("dataset"), "rows": metrics.get("rows"), "label_counts": metrics.get("label_counts"), "data_quality": metrics.get("data_quality"), "comparison_split": metrics.get("comparison_split"), "cv": metrics.get("cv")}


@app.get("/api/model/comparison")
def model_comparison():
    metrics = read_metrics()
    return {"available": bool(metrics), "models": metrics.get("models", []) if metrics else [], "baseline": metrics.get("baseline") if metrics else None}


def _save_history(db: Session, text: str, result: dict):
    row = PredictionHistory(submitted_text=text, predicted_label=result["label"], model_name=result["model_name"], model_version=result["model_version"], score=result["score"])
    db.add(row)
    db.commit()
    db.refresh(row)
    result["history_id"] = row.id
    return result


@app.post("/api/predict")
async def predict(payload: PredictRequest, db: Session = Depends(get_db)):
    text = payload.text.strip() if payload.text else None
    if payload.url:
        try:
            text = await extract_article(payload.url)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            logger.info("URL extraction failed: %s", exc)
            raise HTTPException(status_code=422, detail="Unable to retrieve this article. Paste its text instead.") from exc
    try:
        result = prediction(text)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return _save_history(db, text, result)


@app.post("/api/predict/batch")
def predict_batch(payload: BatchPredictRequest):
    if load_artifact() is None:
        raise HTTPException(status_code=503, detail="No trained model is available. Train the model first.")
    try:
        return {"predictions": [prediction(text) for text in payload.texts]}
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/history")
def history(limit: int = Query(default=50, ge=1, le=200), offset: int = Query(default=0, ge=0), db: Session = Depends(get_db)):
    rows = db.scalars(select(PredictionHistory).order_by(PredictionHistory.created_at.desc()).offset(offset).limit(limit)).all()
    return {"items": [{"id": r.id, "submitted_text": r.submitted_text, "predicted_label": r.predicted_label, "model_name": r.model_name, "model_version": r.model_version, "score": r.score, "created_at": r.created_at.replace(tzinfo=timezone.utc).isoformat()} for r in rows], "limit": limit, "offset": offset}


@app.delete("/api/history/{record_id}")
def delete_history_item(record_id: int, db: Session = Depends(get_db)):
    result = db.execute(delete(PredictionHistory).where(PredictionHistory.id == record_id))
    db.commit()
    if result.rowcount == 0:
        raise HTTPException(status_code=404, detail="History record not found.")
    return {"deleted": True, "id": record_id}


@app.delete("/api/history")
def clear_history(db: Session = Depends(get_db)):
    result = db.execute(delete(PredictionHistory))
    db.commit()
    return {"deleted": result.rowcount or 0}

