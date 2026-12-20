import os
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

for heavy in ("faiss", "fastembed", "groq"):
    sys.modules[heavy] = MagicMock()

os.environ["GROQ_API_KEY"] = "test-key"
os.environ.pop("CONFIDENCE_THRESHOLD", None)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

import app as app_module  


@pytest.fixture
def client():
    from fastapi.testclient import TestClient

    return TestClient(app_module.app)


@pytest.fixture
def fake_results():
    def make(score):
        return [{
            "id": "doc1",
            "question": "What is asthma?",
            "answer": "Asthma is a chronic lung condition.",
            "score": score,
        }]
    return make