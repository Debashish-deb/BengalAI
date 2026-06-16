"""Registry schema definitions aligned with master plan Page 13."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


REQUIRED_SOURCE_FIELDS = (
    "source_id",
    "source_name",
    "license_class",
    "license_status",
    "permission_evidence",
    "language",
    "domain",
    "risk_rating",
)

ALLOWED_LICENSE_STATUSES = {"approved", "conditional", "rejected", "pending"}
REGISTER_LABELS = {
    "bn_formal",
    "bn_conversational_bd",
    "bn_news_anchor",
    "bn_child_friendly",
    "bn_banglish",
}


@dataclass
class SourceRecord:
    source_id: str
    source_name: str
    license_class: str
    license_status: str
    permission_evidence: str
    language: str
    domain: str
    risk_rating: str
    url: str = ""
    owner: str = ""
    expected_size_mb: str = ""
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DocumentRecord:
    document_id: str
    source_id: str
    language: str
    script_ratio_bengali: float
    domain: str
    license_status: str
    permission_evidence: str
    raw_sha256: str
    clean_sha256: str
    pii_status: str = "none_detected"
    register_label: str = "bn_formal"
    age_level: str = ""
    detected_lang: str = "bn"
    lang_confidence: float = 1.0
    lang_bucket: str = "bn"
    dedup_winner_id: str = ""
    duplicate_ids: list[str] = field(default_factory=list)
    text_preview: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if not self.text_preview:
            data.pop("text_preview", None)
        if not self.age_level:
            data.pop("age_level", None)
        return data
