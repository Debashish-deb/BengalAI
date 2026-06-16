"""FastAPI voice endpoint tests."""

from services.banglaai_api.app import create_app


def _client():
    app = create_app()
    return __import__("fastapi.testclient", fromlist=["TestClient"]).TestClient(app)


def test_voice_readiness_endpoint():
    client = _client()
    response = client.get("/v1/voice/readiness")
    assert response.status_code == 200
    payload = response.json()
    assert payload["external_repo_present"] is True
    assert payload["ready_for_prepare"] is True
    assert payload["knowledge_loaded"] is True
    assert payload["api"]["enabled"] is True
    assert "asset_validation" in payload
    assert payload["pipeline"]["apply_lexicon"] is True


def test_voice_prepare_endpoint_rich():
    client = _client()
    response = client.post(
        "/v1/voice/prepare",
        json={"text": "WHO সতর্ক করেছে। মার্কিন যুক্তরাষ্ট্র Google নিয়ে বৈঠক করেছে।"},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["object"] == "voice.prepared_speech"
    assert payload["ready"] is True
    assert payload["normalized"]
    assert payload["speech_text"]
    assert len(payload["chunks"]) >= 1
    assert payload["chunk_details"]
    assert payload["pipeline_stages"]["overrides_applied"] >= 1
    assert "chunking_policy" in payload["asset_metadata"]
    assert any(
        override["source"] == "code_mixed"
        for chunk in payload["chunk_details"]
        for override in chunk["pronunciation_overrides"]
    )


def test_voice_prepare_rejects_empty_text():
    client = _client()
    response = client.post("/v1/voice/prepare", json={"text": "   "})
    assert response.status_code == 422 or response.status_code == 400


def test_chat_completions_includes_voice_prep_for_news_script():
    client = _client()
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "banglaai-news-script",
            "messages": [{"role": "user", "content": "আজকের সংবাদ শিরোনাম"}],
            "response_mode": "news_script",
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert "voice_preparation" in payload["banglaai_metadata"]
    voice = payload["banglaai_metadata"]["voice_preparation"]
    assert voice["response_mode"] == "news_script"
    assert voice["chunks"]
    assert voice["chunk_details"]
    assert voice["speech_text"]
