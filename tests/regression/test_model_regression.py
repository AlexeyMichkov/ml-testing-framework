"""Regression tests against golden datasets (require service on localhost:8000)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[2]
GOLDEN_PATH = PROJECT_ROOT / "data" / "golden" / "medical_responses.json"

with open(GOLDEN_PATH, "r", encoding="utf-8") as f:
    GOLDEN_DATA = json.load(f)


def _case_id(case: dict) -> str:
    return case["input"]


class TestModelRegression:
    @staticmethod
    def _base_url(config: dict) -> str:
        return config["ml_service"]["url"].rstrip("/")

    @staticmethod
    def _timeout(config: dict) -> float:
        return config["ml_service"].get("timeout", 10)

    def _predict(self, config: dict, text: str) -> dict:
        resp = requests.post(
            f"{self._base_url(config)}/api/v1/predict",
            json={"text": text},
            timeout=self._timeout(config),
        )
        assert resp.status_code == 200
        return resp.json()

    @pytest.mark.parametrize("case", GOLDEN_DATA, ids=_case_id)
    def test_category_prediction(self, config, case):
        body = self._predict(config, case["input"])
        assert body["category"] == case["expected_category"]

    @pytest.mark.parametrize("case", GOLDEN_DATA, ids=_case_id)
    def test_confidence_not_degraded(self, config, case):
        body = self._predict(config, case["input"])
        min_confidence = config["test_settings"]["min_confidence"]
        assert float(body["confidence"]) >= min_confidence

    def test_model_version_unchanged(self, config):
        resp = requests.get(
            f"{self._base_url(config)}/health",
            timeout=self._timeout(config),
        )
        assert resp.status_code == 200
        expected_model_version = config["ml_service"]["expected_model_version"]
        assert resp.json()["model_version"] == expected_model_version
