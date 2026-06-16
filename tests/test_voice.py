"""Tests for banglaai_services.voice."""

from banglaai_services.voice import (
    chunk_text_for_speech,
    load_voice_config,
    normalize_for_speech,
    prepare_text_for_tts,
    prepared_speech_to_dict,
    resolve_external_root,
    validate_voice_assets,
    voice_readiness_report,
    with_bangla_terminal,
)
from banglaai_services.voice.assets import load_tts_knowledge
from banglaai_services.voice.pronunciation import apply_pronunciation_rules


def test_load_voice_config():
    config = load_voice_config()
    assert config["voice_pipeline"] == "active"
    assert config["api"]["enabled"] is True
    assert config["pipeline"]["apply_lexicon"] is True
    assert "glossary" in config


def test_voice_readiness_with_cloned_repo():
    report = voice_readiness_report()
    assert report["external_repo_present"] is True
    assert len(report["assets_found"]) >= 3
    assert report["ready_for_prepare"] is True
    assert report["knowledge_loaded"] is True
    assert report["normalization_ready"] is True
    assert report["pronunciation_ready"] is True
    assert report["lexicon_ready"] is True
    assert report["fluency_ready"] is True
    assert report["chunking_ready"] is True
    assert report["api"]["enabled"] is True
    assert report["fluency_prompt_hint"]


def test_validate_voice_assets():
    validation = validate_voice_assets()
    assert validation["assets_validated"] >= 3
    assert validation["all_required_present"] is True
    assert validation["details"]["chunking_policy"]["status"] == "ok"
    assert validation["glossary"]["bangla_acronyms"]["status"] == "ok"


def test_normalize_for_speech_expands_acronym():
    normalized = normalize_for_speech("WHO সতর্ক করেছে।")
    assert "ডব্লিউ এইচ ও" in normalized


def test_normalize_applies_phonetic_fix():
    normalized = normalize_for_speech("মার্কিন যুক্তরাষ্ট্র করেছে।")
    assert "মারকিন" in normalized
    assert "কোরেছে" in normalized


def test_pronunciation_rules_code_mixed():
    config = load_voice_config()
    bundle = load_tts_knowledge(config)
    updated, overrides = apply_pronunciation_rules("Google news update", bundle)
    assert "গুগল" in updated
    assert any(item.surface == "google" for item in overrides)


def test_with_bangla_terminal():
    assert with_bangla_terminal("আজ বৃষ্টি").endswith("।")


def test_prepare_text_for_tts_rich_output():
    prep = prepare_text_for_tts("WHO সতর্ক করেছে। মার্কিন যুক্তরাষ্ট্র Google ব্যবহার করছে।")
    assert prep.normalized
    assert prep.speech_text
    assert prep.model_alias == "banglaai-news-script"
    assert prep.ready is True
    assert prep.chunk_details
    assert prep.pipeline_stages["pronunciation_rules"] is True
    assert "chunking_policy" in prep.asset_metadata

    payload = prepared_speech_to_dict(prep)
    assert payload["speech_text"]
    assert payload["chunk_details"]
    assert payload["pipeline_stages"]


def test_prepare_chunk_pause_hints():
    prep = prepare_text_for_tts("আজ ঢাকায় বৃষ্টি হচ্ছে, ট্রাফিক জ্যামে আটকে আছে যানবাহন।")
    chunk = prep.chunk_details[0]
    assert chunk.pause_ms_after is not None
    assert chunk.fluency.get("target_style") == "news_anchor"


def test_chunk_text_for_speech_respects_sentences():
    text = "এক। দুই। " + ("অ " * 200)
    chunks = chunk_text_for_speech(text, max_chars=100, hard_max_chars=120)
    assert len(chunks) >= 2


def test_resolve_external_root():
    config = load_voice_config()
    root = resolve_external_root(config)
    assert root.name == "droid-news-server"
