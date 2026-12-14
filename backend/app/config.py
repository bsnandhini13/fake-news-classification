from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[2]
from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

MODEL_PATH = Path(os.getenv("TRUTHLENS_MODEL_PATH", ROOT / "models" / "truthlens_model.joblib"))
METRICS_PATH = Path(os.getenv("TRUTHLENS_METRICS_PATH", ROOT / "reports" / "model_comparison.json"))
DATABASE_URL = os.getenv("TRUTHLENS_DATABASE_URL", f"sqlite:///{(ROOT / 'data' / 'truthlens.db').as_posix()}")
FRONTEND_ORIGINS = os.getenv("TRUTHLENS_FRONTEND_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
MAX_TEXT_LENGTH = 100_000

