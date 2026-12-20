import app as app_module


def test_health_reports_docs_and_generation(client, monkeypatch):
    monkeypatch.setattr(app_module, "meta", [1, 2, 3], raising=False)
    monkeypatch.setattr(app_module, "groq_client", object())
    body = client.get("/health").json()
    assert body == {"status": "ok", "docs": 3, "generation_enabled": True}


def test_health_generation_disabled_without_key(client, monkeypatch):
    monkeypatch.setattr(app_module, "meta", [], raising=False)
    monkeypatch.setattr(app_module, "groq_client", None)
    assert client.get("/health").json()["generation_enabled"] is False


def test_empty_query_returns_400(client):
    assert client.post("/ask", json={"query": ""}).status_code == 400


def test_whitespace_query_returns_400(client):
    assert client.post("/ask", json={"query": "   "}).status_code == 400


def test_missing_query_returns_422(client):
    assert client.post("/ask", json={}).status_code == 422


def test_wrong_top_k_type_returns_422(client):
    resp = client.post("/ask", json={"query": "asthma", "top_k": "lots"})
    assert resp.status_code == 422