"""OpenAI-compatible BanglaAI API — master plan Pages 41–42."""

from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone
from typing import Any

import yaml
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from banglaai_core.paths import get_repo_root
from banglaai_eval.human_review import export_reviews_jsonl
from banglaai_eval.reports import list_eval_reports
from banglaai_services.inference import build_inference_backend, serving_status
from banglaai_services.router import ModelRouter
from banglaai_services.safety import moderate_request, moderate_response
from banglaai_services.voice import (
    load_voice_config,
    prepare_text_for_tts,
    prepared_speech_to_dict,
    voice_readiness_report,
)

CONFIG_PATH = get_repo_root() / "configs" / "project.yaml"
VOICE_CONFIG_PATH = get_repo_root() / "configs" / "voice.yaml"


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: str = "banglaai-chat-latest"
    messages: list[ChatMessage]
    temperature: float = Field(default=0.4, ge=0.0, le=2.0)
    max_tokens: int = Field(default=700, ge=1, le=4096)
    response_mode: str = "simple_bangla"
    metadata: dict[str, Any] = Field(default_factory=dict)


class ChatChoice(BaseModel):
    index: int
    message: ChatMessage
    finish_reason: str


class ChatResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: list[ChatChoice]
    usage: dict[str, int]
    banglaai_metadata: dict[str, Any]


class HumanReviewExportRequest(BaseModel):
    reviews: list[dict[str, Any]]
    filename: str | None = None


class VoicePrepareRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Raw Bengali text to prepare for TTS")
    language: str | None = Field(default=None, description="BCP-47 language tag, e.g. bn-BD")


class VoicePrepareResponse(BaseModel):
    object: str = "voice.prepared_speech"
    ready: bool
    raw: str
    normalized: str
    speech_text: str
    language: str
    response_mode: str
    model_alias: str
    chunks: list[str]
    chunk_details: list[dict[str, Any]]
    asset_paths: dict[str, str]
    asset_metadata: dict[str, Any]
    pipeline_stages: dict[str, Any]
    notes: str


def load_project_config() -> dict[str, Any]:
    with CONFIG_PATH.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _build_backend(config: dict[str, Any]):
    return build_inference_backend(config)


def create_app() -> FastAPI:
    config = load_project_config()
    voice_config = load_voice_config(VOICE_CONFIG_PATH)
    voice_api_enabled = bool(voice_config.get("api", {}).get("enabled", False))
    router = ModelRouter(config)
    backend = _build_backend(config)
    metrics = {"requests_total": 0, "refusals_total": 0}

    app = FastAPI(title="BanglaAI API", version="0.2.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    repo_root = get_repo_root()
    frontend_dir = repo_root / "frontend" / "web"
    review_dir = repo_root / "frontend" / "review"
    reports_dir = repo_root / "eval" / "reports"

    if frontend_dir.exists():
        app.mount("/app", StaticFiles(directory=frontend_dir, html=True), name="frontend")
    if review_dir.exists():
        app.mount("/review", StaticFiles(directory=review_dir, html=True), name="review")
    if reports_dir.exists():
        app.mount("/eval/reports", StaticFiles(directory=reports_dir), name="eval_reports")

    @app.get("/")
    def root() -> dict[str, str]:
        links = {
            "service": "banglaai-api",
            "ui": "/app/index.html",
            "human_review": "/review/index.html",
            "eval_reports": "/v1/eval/reports",
        }
        if voice_api_enabled:
            links["voice_readiness"] = "/v1/voice/readiness"
            links["voice_prepare"] = "/v1/voice/prepare"
        return links

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok", "service": "banglaai-api"}

    @app.get("/v1/serving/status")
    def serving_status_endpoint() -> dict[str, Any]:
        serving_cfg = config.get("serving", {})
        status = serving_status(config)
        status["default_model_alias"] = serving_cfg.get(
            "default_model_alias", "banglaai-chat-latest"
        )
        status["active_backend"] = backend.backend_name
        return status

    @app.get("/v1/models")
    def list_models() -> dict[str, Any]:
        aliases = config.get("model_aliases", {})
        return {
            "object": "list",
            "data": [
                {"id": alias, "object": "model", "owned_by": "banglaai"}
                for alias in aliases
            ],
        }

    @app.get("/metrics")
    def metrics_endpoint() -> str:
        return (
            "# BanglaAI metrics\n"
            f"banglaai_requests_total {metrics['requests_total']}\n"
            f"banglaai_refusals_total {metrics['refusals_total']}\n"
        )

    @app.get("/v1/eval/reports")
    def eval_reports(limit: int = 50) -> dict[str, Any]:
        reports = list_eval_reports(limit=max(1, min(limit, 200)))
        return {"object": "list", "count": len(reports), "reports": reports}

    @app.post("/v1/eval/human-reviews")
    def save_human_reviews(body: HumanReviewExportRequest) -> dict[str, Any]:
        if not body.reviews:
            raise HTTPException(status_code=400, detail="reviews required")
        try:
            path = export_reviews_jsonl(body.reviews, filename=body.filename)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"status": "saved", "count": len(body.reviews), "path": str(path)}

    if voice_api_enabled:

        @app.get("/v1/voice/readiness")
        def voice_readiness() -> dict[str, Any]:
            return voice_readiness_report(voice_config)

        @app.post("/v1/voice/prepare", response_model=VoicePrepareResponse)
        def voice_prepare(body: VoicePrepareRequest) -> VoicePrepareResponse:
            text = body.text.strip()
            if not text:
                raise HTTPException(status_code=400, detail="text required")
            prepared = prepare_text_for_tts(text, config=voice_config, language=body.language)
            payload = prepared_speech_to_dict(prepared)
            return VoicePrepareResponse(**payload)

    @app.post("/v1/chat/completions")
    def chat_completions(request: ChatRequest) -> ChatResponse:
        if not request.messages:
            raise HTTPException(status_code=400, detail="messages required")

        metrics["requests_total"] += 1
        user_msg = request.messages[-1].content
        safety = moderate_request(user_msg)
        if not safety.allowed:
            metrics["refusals_total"] += 1
            return _completion_response(
                request.model,
                safety.safe_reply,
                {
                    "model_version": "safety-v1",
                    "safety_status": safety.status,
                    "latency_ms": 0,
                    "retrieval_used": False,
                },
            )

        routed = router.route(request.model, request.response_mode)
        system = router.system_instruction(routed.system_mode)
        start = time.time()
        content, backend_meta = backend.complete(
            model=routed.checkpoint,
            system=system,
            user=user_msg,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
        )
        post = moderate_response(content)
        if not post.allowed:
            metrics["refusals_total"] += 1
            content = post.safe_reply or _default_safe_reply()

        latency_ms = backend_meta.get("latency_ms", int((time.time() - start) * 1000))
        metadata = {
            "model_version": backend_meta.get("model_version", routed.checkpoint),
            "safety_status": post.status if post.allowed else "flagged",
            "latency_ms": latency_ms,
            "retrieval_used": False,
            "response_mode": request.response_mode,
            "system_mode": routed.system_mode,
            "backend": backend_meta.get("backend", backend.backend_name),
            "mock_mode": backend_meta.get("mock_mode", backend.backend_name == "mock"),
        }

        if voice_api_enabled and (
            request.response_mode == "news_script"
            or request.model == "banglaai-news-script"
        ):
            prepared = prepare_text_for_tts(content, config=voice_config)
            metadata["voice_preparation"] = prepared_speech_to_dict(prepared)

        return _completion_response(
            request.model,
            content,
            metadata,
        )

    return app


def _completion_response(model: str, content: str, meta: dict[str, Any]) -> ChatResponse:
    return ChatResponse(
        id=f"chatcmpl-{uuid.uuid4().hex[:12]}",
        created=int(datetime.now(timezone.utc).timestamp()),
        model=model,
        choices=[
            ChatChoice(
                index=0,
                message=ChatMessage(role="assistant", content=content),
                finish_reason="stop",
            )
        ],
        usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        banglaai_metadata=meta,
    )


def _default_safe_reply() -> str:
    return "দুঃখিত, এই উত্তরটি নিরাপদ মানে পড়েনি। অনুগ্রহ করে প্রশ্নটি অন্যভাবে জিজ্ঞেস করুন।"


app = create_app()
