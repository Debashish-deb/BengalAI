"""Model alias routing — master plan Page 41."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from banglaai_core.config import load_project_config


@dataclass
class RoutedModel:
    alias: str
    checkpoint: str
    system_mode: str


class ModelRouter:
    MODE_INSTRUCTIONS = {
        "tutor": "ধাপে ধাপে সহজ বাংলায় শেখাও। বোঝার আগে পরের ধাপে যেও না।",
        "writer": "ব্যাকরণ, টোন ও register উন্নত করো। গুরুত্বপূর্ণ পরিবর্তন ব্যাখ্যা করো।",
        "news_script": "নিরপেক্ষ সংবাদ-পাঠক স্টাইলে লিখো। ছোট বাক্য, স্পষ্ট বিরামচিহ্ন।",
        "translator": "নাম ও ID সংরক্ষণ করো। অর্থ অনুবাদ করো, কাঠামো নয়।",
        "general": "সহায়ক, প্রাকৃতিক বাংলায় উত্তর দাও। ব্যবহারকারীর register মেনে চলো।",
    }

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = config or load_project_config()
        self.aliases = self.config.get("model_aliases", {})

    def route(self, model_alias: str, response_mode: str = "simple_bangla") -> RoutedModel:
        checkpoint = self.aliases.get(model_alias, model_alias)
        mode = self._mode_from_alias(model_alias, response_mode)
        return RoutedModel(alias=model_alias, checkpoint=checkpoint, system_mode=mode)

    def system_instruction(self, mode: str) -> str:
        base = self.MODE_INSTRUCTIONS.get(mode, self.MODE_INSTRUCTIONS["general"])
        if mode == "news_script":
            try:
                from banglaai_services.voice import voice_constraints_for_mode

                return f"{base} {voice_constraints_for_mode()}"
            except Exception:  # noqa: BLE001
                return base
        return base

    def _mode_from_alias(self, alias: str, response_mode: str) -> str:
        mapping = {
            "banglaai-tutor": "tutor",
            "banglaai-news-script": "news_script",
            "banglaai-chat-safe": "general",
        }
        if alias in mapping:
            return mapping[alias]
        if response_mode == "news_anchor" or response_mode == "news_script":
            return "news_script"
        if response_mode == "tutor":
            return "tutor"
        return "general"
