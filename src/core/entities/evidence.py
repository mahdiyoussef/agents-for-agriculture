"""Provider-neutral evidence and query results for reproducible read-only RAG."""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from typing import Literal


@dataclass(frozen=True)
class QueryContext:
    """Server-assigned identity and request settings; never a model permission."""

    user_id: str
    request_id: str
    top_k: int = 5
    mode: Literal["default", "rag", "direct"] = "default"

    def __post_init__(self):
        if not self.user_id or not self.request_id or not 1 <= self.top_k <= 20:
            raise ValueError("A query requires identity, request ID and top_k in [1, 20]")
        if self.mode not in {"default", "rag", "direct"}:
            raise ValueError("Unsupported query mode")


@dataclass(frozen=True)
class EvidenceItem:
    """A public document span; private farm evidence uses authorized field tools."""

    evidence_id: str
    source: str
    text: str
    content_sha256: str
    page: int | str | None = None

    @classmethod
    def from_document(cls, document: dict) -> "EvidenceItem":
        """Normalize a retriever result while retaining stable source identity."""
        metadata = document.get("metadata") or {}
        text = document.get("text", document.get("content", ""))
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Evidence text is required")
        source = str(metadata.get("source") or document.get("source") or "unknown")
        digest = sha256(text.encode("utf-8")).hexdigest()
        identifier = str(document.get("id") or document.get("chunk_id") or digest)
        if any(char in identifier for char in "[]\r\n"):
            raise ValueError("Evidence ID contains citation delimiters")
        return cls(identifier, source, text, digest, metadata.get("page", document.get("page")))


@dataclass(frozen=True)
class EvidenceBundle:
    """Exactly the evidence packed into a generator request, including omissions."""

    items: tuple[EvidenceItem, ...] = ()
    dropped_ids: tuple[str, ...] = ()
    prompt_units: int = 0
    budget_method: str = "utf8-byte-upper-bound"


@dataclass
class Generation:
    """Generated text and measured execution metadata; original three arguments retained."""

    answer: str
    model: str
    provider: str
    sources: list[str] = field(default_factory=list)
    evidence: tuple[EvidenceItem, ...] = ()
    status: str = "answered"
    warnings: list[str] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)
