"""Mock ML-service FastAPI application.

Endpoints:
  POST /api/v1/predict  -> run (mock) inference
  GET  /health          -> liveness/health check
"""

from __future__ import annotations

import random
import time
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

try:
    from ml_service.model import MODEL_VERSION, generate_response, predict_category
    from ml_service.preprocessing import MAX_TEXT_LENGTH, clean_text, validate_input
except ImportError:  # pragma: no cover - allow running as a standalone module
    from model import MODEL_VERSION, generate_response, predict_category
    from preprocessing import MAX_TEXT_LENGTH, clean_text, validate_input

# Simulated processing latency (milliseconds), drawn with random.uniform.
MIN_DELAY_MS = 50.0
MAX_DELAY_MS = 200.0

app = FastAPI(title="Mock ML Service", version=MODEL_VERSION)


class PredictRequest(BaseModel):
    """Request body for POST /api/v1/predict."""

    text: str = Field(
        ...,  # required: omission -> HTTP 422 (FastAPI/Pydantic)
        max_length=MAX_TEXT_LENGTH,
        description="Input text, 1-1000 characters. Empty -> HTTP 400.",
    )
    user_id: Optional[str] = Field(default=None, description="Optional user identifier.")


class PredictResponse(BaseModel):
    """Response body for POST /api/v1/predict."""

    answer: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    category: str
    processing_time_ms: float
    model_version: str


class HealthResponse(BaseModel):
    """Response body for GET /health."""

    status: str
    model_version: str


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Health check."""
    return HealthResponse(status="healthy", model_version=MODEL_VERSION)


@app.post("/api/v1/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    """Run mock inference on ``request.text``.

    - empty / whitespace-only / punctuation-only text -> HTTP 400
    - missing ``text`` -> HTTP 422 (schema validation)
    - ``text`` longer than 1000 characters -> HTTP 422 (schema validation)
    - simulated latency: random.uniform(50, 200) ms
    """
    raw_text = request.text

    # Present-but-empty text -> 400 (distinct from missing text -> 422).
    if not validate_input(raw_text, max_length=MAX_TEXT_LENGTH):
        raise HTTPException(
            status_code=400,
            detail="text must not be empty and must contain 1-1000 characters",
        )

    cleaned_text = clean_text(raw_text)

    # Simulated processing latency: 50-200 ms.
    delay_ms = random.uniform(MIN_DELAY_MS, MAX_DELAY_MS)
    time.sleep(delay_ms / 1000.0)

    category = predict_category(cleaned_text)
    answer = generate_response(category, cleaned_text)

    return PredictResponse(
        answer=answer,
        confidence=round(random.uniform(0.7, 0.95), 2),  # ← вычисление на каждый запрос
        category=category,
        processing_time_ms=round(delay_ms, 3),
        model_version=MODEL_VERSION,
    )
