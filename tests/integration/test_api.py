"""Integration tests for the mock ML-service API (require service on localhost:8000)."""

from __future__ import annotations

import jsonschema
import requests

from ml_service.model import MODEL_VERSION

PREDICT_SCHEMA = {
    "type": "object",
    "required": [
        "answer",
        "confidence",
        "category",
        "processing_time_ms",
        "model_version",
    ],
    "properties": {
        "answer": {"type": "string"},
        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "category": {"type": "string"},
        "processing_time_ms": {"type": "number"},
        "model_version": {"type": "string"},
    },
    "additionalProperties": True,
}


class TestMLPipeline:
    @staticmethod
    def _base_url(config: dict) -> str:
        return config["ml_service"]["url"].rstrip("/")

    @staticmethod
    def _timeout(config: dict) -> float:
        return config["ml_service"].get("timeout", 10)

    def test_health_check(self, config):
        resp = requests.get(
            f"{self._base_url(config)}/health",
            timeout=self._timeout(config),
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "healthy"
        assert "model_version" in body
        assert body["model_version"] == MODEL_VERSION

    def test_valid_request_returns_200(self, config, sample_request):
        resp = requests.post(
            f"{self._base_url(config)}/api/v1/predict",
            json=sample_request,
            timeout=self._timeout(config),
        )
        assert resp.status_code == 200

    def test_response_schema(self, config, sample_request):
        resp = requests.post(
            f"{self._base_url(config)}/api/v1/predict",
            json=sample_request,
            timeout=self._timeout(config),
        )
        assert resp.status_code == 200
        body = resp.json()

        # JSON Schema validation (jsonschema)
        jsonschema.validate(instance=body, schema=PREDICT_SCHEMA)

        # Explicit contract checks
        for field in PREDICT_SCHEMA["required"]:
            assert field in body, f"missing required field: {field}"
        assert isinstance(body["answer"], str)
        assert isinstance(body["category"], str)
        assert isinstance(body["model_version"], str)
        assert body["model_version"] == MODEL_VERSION
        assert 0.0 <= float(body["confidence"]) <= 1.0
        assert float(body["processing_time_ms"]) >= 0.0

    def test_response_time_under_sla(self, config, sample_request):
        resp = requests.post(
            f"{self._base_url(config)}/api/v1/predict",
            json=sample_request,
            timeout=self._timeout(config),
        )
        assert resp.status_code == 200
        body = resp.json()
        max_response_time_ms = config["test_settings"]["max_response_time_ms"]
        assert float(body["processing_time_ms"]) < max_response_time_ms

    def test_empty_input_returns_400(self, config):
        resp = requests.post(
            f"{self._base_url(config)}/api/v1/predict",
            json={"text": ""},
            timeout=self._timeout(config),
        )
        assert resp.status_code == 400

    def test_missing_text_field_returns_422(self, config):
        resp = requests.post(
            f"{self._base_url(config)}/api/v1/predict",
            json={},
            timeout=self._timeout(config),
        )
        assert resp.status_code == 422
