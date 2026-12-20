import numpy as np

import app as app_module


class FakeEmbedder:
    def embed(self, texts):
        return [[0.1, 0.2, 0.3] for _ in texts]


class FakeIndex:
    def search(self, q_emb, top_k):
        return np.array([[0.9, 0.5, 0.0]]), np.array([[1, 0, -1]])


def test_retrieve_maps_scores_to_docs_and_skips_missing(monkeypatch):
    meta = [
        {"id": "a", "question": "Qa", "answer": "Aa"},
        {"id": "b", "question": "Qb", "answer": "Ab"},
    ]
    monkeypatch.setattr(app_module, "embedder", FakeEmbedder(), raising=False)
    monkeypatch.setattr(app_module, "index", FakeIndex(), raising=False)
    monkeypatch.setattr(app_module, "meta", meta, raising=False)

    results = app_module.retrieve("anything", 3)

    assert [r["id"] for r in results] == ["b", "a"]
    assert results[0]["score"] == 0.9
    assert len(results) == 2


def test_build_context_formats_sources():
    ctx = app_module.build_context([
        {"question": "Q1", "answer": "A1"},
        {"question": "Q2", "answer": "A2"},
    ])
    assert "[Source 1] Q: Q1\nA: A1" in ctx
    assert "[Source 2] Q: Q2\nA: A2" in ctx
