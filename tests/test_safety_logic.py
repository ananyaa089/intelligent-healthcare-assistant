import app as app_module


def patch_retrieve(monkeypatch, results):
    monkeypatch.setattr(app_module, "retrieve", lambda q, k: results)


def forbid_llm(monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("LLM must not be called")
    monkeypatch.setattr(app_module, "generate_answer", boom)


def test_no_results_returns_fallback(client, monkeypatch):
    patch_retrieve(monkeypatch, [])
    forbid_llm(monkeypatch)
    body = client.post("/ask", json={"query": "zzzz"}).json()
    assert body["answer"] == app_module.FALLBACK_MESSAGE
    assert body["confidence"] == "none"
    assert body["sources"] == []


def test_low_score_returns_fallback_and_skips_llm(client, monkeypatch, fake_results):
    patch_retrieve(monkeypatch, fake_results(0.10))
    forbid_llm(monkeypatch)
    body = client.post("/ask", json={"query": "random question"}).json()
    assert body["answer"] == app_module.FALLBACK_MESSAGE
    assert body["confidence"] == "low"


def test_score_just_below_threshold_is_fallback(client, monkeypatch, fake_results):
    patch_retrieve(monkeypatch, fake_results(app_module.CONFIDENCE_THRESHOLD - 0.01))
    forbid_llm(monkeypatch)
    assert client.post("/ask", json={"query": "x"}).json()["confidence"] == "low"


def test_score_at_threshold_is_answered(client, monkeypatch, fake_results):
    patch_retrieve(monkeypatch, fake_results(app_module.CONFIDENCE_THRESHOLD))
    monkeypatch.setattr(app_module, "generate_answer", lambda q, r: "LLM answer")
    body = client.post("/ask", json={"query": "asthma"}).json()
    assert body["answer"] == "LLM answer"
    assert body["confidence"] == "medium"


def test_high_score_gets_high_confidence(client, monkeypatch, fake_results):
    patch_retrieve(monkeypatch, fake_results(0.85))
    monkeypatch.setattr(app_module, "generate_answer", lambda q, r: "LLM answer")
    body = client.post("/ask", json={"query": "asthma"}).json()
    assert body["confidence"] == "high"
    assert body["top_score"] == 0.85


def test_without_groq_returns_raw_top_answer(client, monkeypatch, fake_results):
    patch_retrieve(monkeypatch, fake_results(0.85))
    monkeypatch.setattr(app_module, "groq_client", None)
    forbid_llm(monkeypatch)
    body = client.post("/ask", json={"query": "asthma"}).json()
    assert body["answer"] == "Asthma is a chronic lung condition."


def test_llm_failure_falls_back_to_retrieval(client, monkeypatch, fake_results):
    patch_retrieve(monkeypatch, fake_results(0.85))

    def broken(*args, **kwargs):
        raise RuntimeError("Groq is down")

    monkeypatch.setattr(app_module, "generate_answer", broken)
    resp = client.post("/ask", json={"query": "asthma"})
    assert resp.status_code == 200
    assert resp.json()["answer"] == "Asthma is a chronic lung condition."


def test_every_response_has_a_disclaimer(client, monkeypatch, fake_results):
    for results in ([], fake_results(0.1), fake_results(0.9)):
        patch_retrieve(monkeypatch, results)
        monkeypatch.setattr(app_module, "generate_answer", lambda q, r: "ok")
        body = client.post("/ask", json={"query": "asthma"}).json()
        assert "not medical advice" in body["disclaimer"].lower()

def test_llm_failure_is_reported(client, monkeypatch, fake_results):
    patch_retrieve(monkeypatch, fake_results(0.85))
    def broken(*a, **k):
        raise RuntimeError("down")
    monkeypatch.setattr(app_module, "generate_answer", broken)
    assert client.post("/ask", json={"query": "asthma"}).json()["generated_by"] == "retrieval_fallback"