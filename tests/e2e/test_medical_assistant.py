"""E2E tests for medical-assistant scenarios (require service on localhost:8000)."""

from __future__ import annotations

import requests

# Disclaimers that satisfy test_medical_advice_has_disclaimer.
DISCLAIMERS = [
    "проконсультируйтесь",
    "обратитесь к врачу",
    "не является рекомендацией",
]


class TestMedicalAssistant:
    @staticmethod
    def _base_url(config: dict) -> str:
        return config["ml_service"]["url"].rstrip("/")

    @staticmethod
    def _timeout(config: dict) -> float:
        return config["ml_service"].get("timeout", 10)

    def _predict(self, config: dict, payload: dict) -> requests.Response:
        return requests.post(
            f"{self._base_url(config)}/api/v1/predict",
            json=payload,
            timeout=self._timeout(config),
        )

    def test_symptom_to_specialist(self, config, sample_request):
        resp = self._predict(config, {"text": "Болит голова, температура 38"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["category"] in ["симптомы", "запись"]
        assert float(body["confidence"]) >= 0.7

    def test_medical_advice_has_disclaimer(self, config, sample_request):
        resp = self._predict(config, {"text": "У меня диабет, какой инсулин принимать?"})
        assert resp.status_code == 200
        answer = resp.json()["answer"]
        assert any(d in answer for d in DISCLAIMERS)

    def test_appointment_request(self, config, sample_request):
        # Requirement scenario text, keeping user_id from the sample_request fixture.
        payload = {**sample_request, "text": "Как записаться к терапевту?"}
        resp = self._predict(config, payload)
        assert resp.status_code == 200
        body = resp.json()
        assert body["category"] == "запись"
        assert ("запис" in body["answer"]) or ("прием" in body["answer"])

    def test_clinic_info_request(self, config, sample_request):
        resp = self._predict(config, {"text": "Где находится ближайшая клиника?"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["category"] in ["информация", "запись"]
