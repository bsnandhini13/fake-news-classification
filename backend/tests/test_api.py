import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.app.database import Base, get_db
from backend.app.main import app
from backend.app.models import PredictionHistory

test_engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
TestSession = sessionmaker(bind=test_engine, autoflush=False, autocommit=False)


def override_test_database():
    session = TestSession()
    try:
        yield session
    finally:
        session.close()


app.dependency_overrides[get_db] = override_test_database
client = TestClient(app)


@pytest.fixture(autouse=True)
def isolated_state(monkeypatch):
    Base.metadata.drop_all(bind=test_engine)
    Base.metadata.create_all(bind=test_engine)
    monkeypatch.setattr("backend.app.main.load_artifact", lambda: None)
    monkeypatch.setattr("backend.app.main.read_metrics", lambda: None)
    monkeypatch.setattr("backend.app.service.load_artifact", lambda: None)


def test_health_and_model_unavailable_is_explicit():
    assert client.get("/health").status_code == 200
    assert client.get("/api/model/info").json()["available"] is False
    assert client.get("/api/model/metrics").json()["available"] is False


def test_predict_validates_input_and_does_not_fake_result():
    assert client.post("/api/predict", json={"text": ""}).status_code == 422
    assert client.post("/api/predict", json={"text": "This article has sufficient length to pass input validation."}).status_code == 503


def test_history_reads_and_clears():
    with TestSession() as db:
        db.add(PredictionHistory(submitted_text="A sufficiently long test article body for storage", predicted_label="Fake", model_name="test fixture", model_version="test", score=0.4))
        db.commit()
    assert client.get("/api/history").status_code == 200
    assert len(client.get("/api/history").json()["items"]) == 1
    response = client.delete("/api/history")
    assert response.status_code == 200
    assert response.json()["deleted"] == 1


def test_history_individual_delete():
    with TestSession() as db:
        row = PredictionHistory(submitted_text="Another test article with a sufficiently long body", predicted_label="Real", model_name="test fixture", model_version="test", score=None)
        db.add(row)
        db.commit()
        record_id = row.id
    assert client.delete(f"/api/history/{record_id}").status_code == 200
    assert client.delete(f"/api/history/{record_id}").status_code == 404


def test_batch_limits_and_validates_text():
    assert client.post("/api/predict/batch", json={"texts": []}).status_code == 422
    assert client.post("/api/predict/batch", json={"texts": ["valid text with more than twenty characters"]}).status_code == 503


@pytest.mark.parametrize("url", ["file:///etc/passwd", "http://127.0.0.1/admin", "https://user:pass@example.com/article"])
def test_url_input_rejects_unsafe_or_invalid_urls(url):
    response = client.post("/api/predict", json={"url": url})
    assert response.status_code == 422

