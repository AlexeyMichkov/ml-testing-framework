"""Stability tests for non-deterministic ML behavior (require service on localhost:8000)."""

from __future__ import annotations

from collections import Counter

import pytest
import requests

TEST_TEXT = "Болит голова, температура 38"  # deterministic category: "симптомы"


@pytest.mark.stability
class TestModelStability:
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

    def test_category_stability(self, config):
        runs = int(config["test_settings"]["stability_runs"])
        threshold = float(config["test_settings"]["stability_threshold"])

        categories = Counter(
            self._predict(config, TEST_TEXT)["category"] for _ in range(runs)
        )

        _most_common_category, count = categories.most_common(1)[0]
        frequency = count / runs
        assert frequency >= threshold, (
            f"category stability {frequency:.2f} < {threshold}; distribution={dict(categories)}"
        )

    def test_confidence_variance(self, config):
        runs = int(config["test_settings"]["stability_runs"])

        confidences = [
            float(self._predict(config, TEST_TEXT)["confidence"]) for _ in range(runs)
        ]

        spread = max(confidences) - min(confidences)
        assert spread <= 0.3, f"confidence spread {spread:.4f} > 0.3; values={confidences}"
