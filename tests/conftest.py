"""Shared pytest fixtures."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

CONFIG_PATH = PROJECT_ROOT / "config" / "test_config.yaml"


@pytest.fixture(scope="session")
def config() -> dict:
    """Load test configuration from config/test_config.yaml."""
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@pytest.fixture
def sample_request() -> dict:
    """A minimal valid POST /api/v1/predict payload."""
    return {"text": "Как записаться к врачу?", "user_id": "test_user_123"}
