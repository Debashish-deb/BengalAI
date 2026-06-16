"""Inference backend selection and mock chat tests."""

from __future__ import annotations

import pytest

from banglaai_eval.inference import mock_completion
from banglaai_services.inference import (
    MockInferenceBackend,
    OpenAICompatibleInferenceBackend,
    VllmInferenceBackend,
    build_inference_backend,
    serving_status,
)
from services.banglaai_api.app import create_app


@pytest.fixture(autouse=True)
def _clear_inference_env(monkeypatch):
    for key in (
        "BANGLAAI_VLLM_URL",
        "BANGLAAI_OPENAI_API_BASE",
        "OPENAI_API_BASE",
        "BANGLAAI_OPENAI_API_KEY",
        "OPENAI_API_KEY",
        "BANGLAAI_OPENAI_MODEL",
        "BANGLAAI_HF_MODEL",
        "BANGLAAI_HF_DEVICE",
    ):
        monkeypatch.delenv(key, raising=False)


def test_mock_greeting_not_echo():
    reply = mock_completion("কেমন আছো")
    assert "[mock]" not in reply
    assert "ভালো" in reply


def test_mock_greeting_ascii():
    reply = mock_completion("KEMON ACHEN")
    assert "[mock]" not in reply
    assert "ভালো" in reply


def test_build_backend_defaults_to_mock():
    backend = build_inference_backend({})
    assert backend.backend_name == "mock"


def test_build_backend_vllm_priority(monkeypatch):
    monkeypatch.setenv("BANGLAAI_VLLM_URL", "http://localhost:8000/v1")
    monkeypatch.setenv("BANGLAAI_OPENAI_API_BASE", "https://api.openai.com/v1")
    backend = build_inference_backend({})
    assert isinstance(backend, VllmInferenceBackend)


def test_build_backend_openai_compatible(monkeypatch):
    monkeypatch.setenv("BANGLAAI_OPENAI_API_BASE", "https://api.openai.com/v1")
    monkeypatch.setenv("BANGLAAI_OPENAI_API_KEY", "sk-test")
    backend = build_inference_backend({})
    assert isinstance(backend, OpenAICompatibleInferenceBackend)
    assert backend.default_model == "gpt-4o-mini"


def test_build_backend_hf_from_config(monkeypatch):
    config = {"serving": {"inference": {"hf_model": "Qwen/Qwen2.5-0.5B-Instruct"}}}
    backend = build_inference_backend(config)
    assert backend.backend_name == "hf_local"


def test_serving_status_mock_hints():
    status = serving_status({})
    assert status["mock_mode"] is True
    assert status["backend"] == "mock"
    assert any("BANGLAAI_VLLM_URL" in hint for hint in status["hints"])


def test_serving_status_endpoint():
    client = __import__("fastapi.testclient", fromlist=["TestClient"]).TestClient(create_app())
    response = client.get("/v1/serving/status")
    assert response.status_code == 200
    payload = response.json()
    assert payload["mock_mode"] is True
    assert payload["default_model_alias"] == "banglaai-chat-latest"
    assert payload["active_backend"] == "mock"


def test_chat_completions_mock_mode_metadata():
    client = __import__("fastapi.testclient", fromlist=["TestClient"]).TestClient(create_app())
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "banglaai-chat-latest",
            "messages": [{"role": "user", "content": "কেমন আছো"}],
            "response_mode": "simple_bangla",
        },
    )
    assert response.status_code == 200
    payload = response.json()
    meta = payload["banglaai_metadata"]
    assert meta["mock_mode"] is True
    assert meta["backend"] == "mock"
    content = payload["choices"][0]["message"]["content"]
    assert "[mock]" not in content
