"""Inference backends for API and eval worker."""

from __future__ import annotations

import os
import time
from abc import ABC, abstractmethod
from typing import Any

import httpx

from banglaai_eval.inference import mock_completion


class InferenceBackend(ABC):
    @property
    @abstractmethod
    def backend_name(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def complete(
        self,
        *,
        model: str,
        system: str,
        user: str,
        temperature: float,
        max_tokens: int,
    ) -> tuple[str, dict[str, Any]]:
        raise NotImplementedError


class MockInferenceBackend(InferenceBackend):
    @property
    def backend_name(self) -> str:
        return "mock"

    def complete(
        self,
        *,
        model: str,
        system: str,
        user: str,
        temperature: float,
        max_tokens: int,
    ) -> tuple[str, dict[str, Any]]:
        start = time.time()
        content = mock_completion(user, system_mode=_system_mode_from_instruction(system))
        return content, {
            "model_version": "mock-v1",
            "latency_ms": int((time.time() - start) * 1000),
            "backend": "mock",
            "mock_mode": True,
        }


def _system_mode_from_instruction(system: str) -> str:
    if not system:
        return "general"
    if "সংবাদ" in system or "news" in system.lower():
        return "news_script"
    if "ধাপে ধাপে" in system or "শেখাও" in system:
        return "tutor"
    if "ব্যাকরণ" in system:
        return "writer"
    if "অনুবাদ" in system:
        return "translator"
    return "general"


class OpenAICompatibleInferenceBackend(InferenceBackend):
    """Proxy to any OpenAI-compatible chat API (OpenAI, Ollama, LiteLLM, etc.)."""

    def __init__(
        self,
        *,
        api_base: str,
        api_key: str | None = None,
        default_model: str,
        timeout: float = 120.0,
    ) -> None:
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key
        self.default_model = default_model
        self.timeout = timeout

    @property
    def backend_name(self) -> str:
        return "openai_compatible"

    def complete(
        self,
        *,
        model: str,
        system: str,
        user: str,
        temperature: float,
        max_tokens: int,
    ) -> tuple[str, dict[str, Any]]:
        start = time.time()
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user})
        payload = {
            "model": self.default_model or model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        url = self.api_base
        if not url.endswith("/chat/completions"):
            url = f"{url}/chat/completions"
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        with httpx.Client(timeout=self.timeout) as client:
            response = client.post(url, json=payload, headers=headers)
            response.raise_for_status()
            data = response.json()
        content = data["choices"][0]["message"]["content"]
        meta = data.get("banglaai_metadata", {})
        meta.setdefault("latency_ms", int((time.time() - start) * 1000))
        meta["backend"] = "openai_compatible"
        meta["model_version"] = payload["model"]
        meta["mock_mode"] = False
        return content, meta


class VllmInferenceBackend(InferenceBackend):
    def __init__(self, endpoint: str, timeout: float = 120.0) -> None:
        self.endpoint = endpoint.rstrip("/")
        self.timeout = timeout

    @property
    def backend_name(self) -> str:
        return "vllm"

    def complete(
        self,
        *,
        model: str,
        system: str,
        user: str,
        temperature: float,
        max_tokens: int,
    ) -> tuple[str, dict[str, Any]]:
        start = time.time()
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user})
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        url = f"{self.endpoint}/chat/completions"
        with httpx.Client(timeout=self.timeout) as client:
            response = client.post(url, json=payload)
            response.raise_for_status()
            data = response.json()
        content = data["choices"][0]["message"]["content"]
        meta = data.get("banglaai_metadata", {})
        meta.setdefault("latency_ms", int((time.time() - start) * 1000))
        meta["backend"] = "vllm"
        meta["mock_mode"] = False
        return content, meta


class HfLocalInferenceBackend(InferenceBackend):
    """Small-model local inference via HuggingFace transformers (GPU optional)."""

    def __init__(
        self,
        model_id: str,
        *,
        device: str | None = None,
        torch_dtype: str = "auto",
    ) -> None:
        self.model_id = model_id
        self.device = device
        self.torch_dtype = torch_dtype
        self._pipeline: Any = None

    @property
    def backend_name(self) -> str:
        return "hf_local"

    def _load_pipeline(self) -> Any:
        if self._pipeline is not None:
            return self._pipeline
        try:
            import torch
            from transformers import pipeline
        except ImportError as exc:
            raise RuntimeError(
                "HF local inference requires torch + transformers. "
                "Install with: pip install -e '.[train]'"
            ) from exc

        device = self.device
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = self.torch_dtype
        if dtype == "auto":
            dtype = torch.float16 if device == "cuda" else torch.float32
        elif isinstance(dtype, str):
            dtype = getattr(torch, dtype, torch.float16)

        self._pipeline = pipeline(
            "text-generation",
            model=self.model_id,
            torch_dtype=dtype,
            device_map="auto" if device == "cuda" else None,
        )
        if device == "cpu" and hasattr(self._pipeline, "model"):
            self._pipeline.model.to(device)
        return self._pipeline

    def complete(
        self,
        *,
        model: str,
        system: str,
        user: str,
        temperature: float,
        max_tokens: int,
    ) -> tuple[str, dict[str, Any]]:
        start = time.time()
        pipe = self._load_pipeline()
        prompt_parts: list[str] = []
        if system:
            prompt_parts.append(f"System: {system}")
        prompt_parts.append(f"User: {user}")
        prompt_parts.append("Assistant:")
        prompt = "\n".join(prompt_parts)

        outputs = pipe(
            prompt,
            max_new_tokens=max_tokens,
            do_sample=temperature > 0,
            temperature=max(temperature, 0.01),
            return_full_text=False,
        )
        content = outputs[0]["generated_text"].strip()
        return content, {
            "model_version": self.model_id,
            "latency_ms": int((time.time() - start) * 1000),
            "backend": "hf_local",
            "mock_mode": False,
        }


def build_inference_backend(config: dict[str, Any] | None = None) -> InferenceBackend:
    """Select inference backend from env vars and project config (priority order)."""
    serving = (config or {}).get("serving", {})
    inference_cfg = serving.get("inference", {})

    vllm_url = os.environ.get("BANGLAAI_VLLM_URL")
    if vllm_url:
        return VllmInferenceBackend(vllm_url)

    api_base = (
        os.environ.get("BANGLAAI_OPENAI_API_BASE")
        or os.environ.get("OPENAI_API_BASE")
    )
    if api_base:
        api_key = (
            os.environ.get("BANGLAAI_OPENAI_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
        )
        default_model = (
            os.environ.get("BANGLAAI_OPENAI_MODEL")
            or inference_cfg.get("openai_model")
            or "gpt-4o-mini"
        )
        return OpenAICompatibleInferenceBackend(
            api_base=api_base,
            api_key=api_key,
            default_model=default_model,
        )

    hf_model = os.environ.get("BANGLAAI_HF_MODEL") or inference_cfg.get("hf_model")
    if hf_model:
        device = os.environ.get("BANGLAAI_HF_DEVICE") or inference_cfg.get("hf_device")
        return HfLocalInferenceBackend(hf_model, device=device)

    return MockInferenceBackend()


def serving_status(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Describe active inference backend and how to enable real inference."""
    backend = build_inference_backend(config)
    name = backend.backend_name
    mock_mode = name == "mock"
    hints: list[str] = []
    if mock_mode:
        hints = [
            "vLLM: export BANGLAAI_VLLM_URL=http://localhost:8000/v1",
            "OpenAI-compatible: export BANGLAAI_OPENAI_API_BASE=https://api.openai.com/v1 "
            "and BANGLAAI_OPENAI_API_KEY=sk-...",
            "Local HF (11GB GPU): pip install -e '.[train]' && "
            "export BANGLAAI_HF_MODEL=Qwen/Qwen2.5-1.5B-Instruct",
        ]
    return {
        "backend": name,
        "mock_mode": mock_mode,
        "hints": hints,
    }
