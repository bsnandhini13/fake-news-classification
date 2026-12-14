from __future__ import annotations

import ipaddress
import asyncio
import json
import logging
import socket
from functools import lru_cache
from html.parser import HTMLParser
from urllib.parse import urlparse

import httpx
import joblib

from .config import MAX_TEXT_LENGTH, METRICS_PATH, MODEL_PATH
from ml.src.explain import explain_text

logger = logging.getLogger("truthlens")


@lru_cache(maxsize=1)
def load_artifact():
    if not MODEL_PATH.is_file():
        return None
    try:
        artifact = joblib.load(MODEL_PATH)
        if not isinstance(artifact, dict) or "pipeline" not in artifact:
            raise ValueError("Model artifact has an unsupported format")
        return artifact
    except Exception:
        logger.exception("Unable to load model artifact")
        return None


def read_metrics() -> dict | None:
    if not METRICS_PATH.is_file():
        return None
    try:
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        logger.exception("Unable to read model metrics")
        return None


def prediction(text: str) -> dict:
    artifact = load_artifact()
    if artifact is None:
        raise RuntimeError("No trained model is available. Add the WELFake dataset and run the ML training workflow first.")
    pipeline = artifact["pipeline"]
    label_value = int(pipeline.predict([text])[0])
    classifier = pipeline.named_steps["classifier"]
    raw_score = None
    score_kind = None
    if hasattr(classifier, "predict_proba"):
        probabilities = pipeline.predict_proba([text])[0]
        raw_score = float(probabilities[label_value])
        score_kind = "uncalibrated_model_probability"
    elif hasattr(classifier, "decision_function"):
        decision = pipeline.decision_function([text])
        raw_score = float(decision[0])
        score_kind = "decision_score"
    label = "Real" if label_value == 1 else "Fake"
    return {
        "label": label,
        "label_id": label_value,
        "score": raw_score,
        "score_kind": score_kind,
        "confidence": None,
        "explanation": explain_text(pipeline, text),
        "model_name": artifact.get("model_name", classifier.__class__.__name__),
        "model_version": "1.0.0",
        "notice": "This is a text classifier prediction, not independent verification of factual claims.",
    }


class ArticleTextParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts: list[str] = []
        self.skip = 0
        self.capture = False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag in {"script", "style", "noscript", "nav", "footer", "header"}:
            self.skip += 1
        if tag in {"article", "main"} or (tag == "p" and not self.skip):
            self.capture = True

    def handle_endtag(self, tag):
        if tag in {"script", "style", "noscript", "nav", "footer", "header"} and self.skip:
            self.skip -= 1
        if tag in {"p", "article", "main"}:
            self.capture = False

    def handle_data(self, data):
        cleaned = " ".join(data.split())
        if cleaned and not self.skip and self.capture:
            self.parts.append(cleaned)


async def extract_article(url: str) -> str:
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("Enter a public http or https article URL.")
    try:
        loop = asyncio.get_running_loop()
        addresses = await asyncio.wait_for(
            loop.getaddrinfo(parsed.hostname, parsed.port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM),
            timeout=3.0,
        )
    except (OSError, asyncio.TimeoutError) as exc:
        raise ValueError("The article host could not be resolved.") from exc
    for address in addresses:
        ip = ipaddress.ip_address(address[4][0])
        if not ip.is_global:
            raise ValueError("Private or local network URLs are not supported.")
    async with httpx.AsyncClient(timeout=8.0, follow_redirects=False, headers={"User-Agent": "TruthLensAI/1.0 (article text extraction)"}) as client:
        response = await client.get(url)
    if response.is_redirect:
        raise ValueError("This URL redirects. Use the final public article URL directly.")
    response.raise_for_status()
    if "text/html" not in response.headers.get("content-type", "").lower():
        raise ValueError("The URL did not return an HTML article page.")
    if len(response.content) > 2_000_000:
        raise ValueError("The article page is too large to process.")
    parser = ArticleTextParser()
    parser.feed(response.text[:2_000_000])
    text = " ".join(parser.parts)
    if len(text) < 100:
        raise ValueError("Could not extract enough article text. Paste the article text instead.")
    return text[:MAX_TEXT_LENGTH]

