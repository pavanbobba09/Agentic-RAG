"""Staged, injectable retrieval and deterministic citation validation.

The service in this module is deliberately independent from the agent graph.
Production requests and evaluation runs can therefore use the exact same
retrieval behavior while injecting different indexes and graders.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Callable

from agents.relevance_grader import grade_document
from config import (
    MAX_CONTEXT_SOURCES,
    RELEVANCE_THRESHOLD,
    TOP_K_DOCS,
    TOP_K_MESSAGES,
)
from memory.vectorstore import MessageIndex
from retriever.models import RetrievedSource
from retriever.vectorstore import DocumentIndex

Grader = Callable[[str, str], float]

_CITATION_PATTERN = re.compile(r"\[([DM]\d+)\]")
_INSUFFICIENT_ANSWER_PATTERNS = (
    re.compile(r"\bi (?:do not|don't) (?:have|know|find)\b", re.IGNORECASE),
    re.compile(r"\bi (?:could not|couldn't|cannot|can't) (?:find|answer|determine)\b", re.IGNORECASE),
    re.compile(r"\binsufficient (?:information|evidence|context)\b", re.IGNORECASE),
    re.compile(r"\bnot enough (?:information|evidence|context)\b", re.IGNORECASE),
    re.compile(r"\bthe (?:sources|context) (?:do not|don't) (?:say|provide|contain)\b", re.IGNORECASE),
)
_ASSISTANT_RECALL_PATTERNS = (
    re.compile(r"\bwhat did you (?:say|tell|answer|recommend|suggest)\b", re.IGNORECASE),
    re.compile(r"\bwhat (?:have|had) you (?:said|told|answered|recommended|suggested)\b", re.IGNORECASE),
    re.compile(r"\b(?:your|the assistant'?s) (?:previous|prior|earlier|last) (?:answer|message|response|recommendation|suggestion)\b", re.IGNORECASE),
    re.compile(r"\b(?:repeat|recall|summari[sz]e|remind me of) what you (?:said|told|answered|recommended|suggested)\b", re.IGNORECASE),
    re.compile(r"\b(?:you|the assistant) previously (?:said|told|answered|recommended|suggested)\b", re.IGNORECASE),
)


@dataclass(frozen=True)
class RetrievalResult:
    """Complete output of a retrieval pass."""

    candidate_sources: list[RetrievedSource]
    sources: list[RetrievedSource]
    relevance_score: float
    sufficient: bool


@dataclass(frozen=True)
class CitationValidation:
    """Deterministic structural and trust-policy citation result."""

    valid: bool
    cited_ids: tuple[str, ...]
    errors: tuple[str, ...]


def is_assistant_recall_question(question: str) -> bool:
    """Return whether a question explicitly asks what the assistant said."""

    return any(pattern.search(question or "") for pattern in _ASSISTANT_RECALL_PATTERNS)


class CitationValidator:
    """Validate citations before any optional semantic grounding judgment.

    This validator intentionally makes no LLM call. It establishes invariants
    that a probabilistic grounding judge must not be allowed to override.
    """

    def validate(
        self,
        answer: str,
        sources: Sequence[RetrievedSource],
        question: str = "",
    ) -> CitationValidation:
        answer = answer or ""
        source_by_citation = {
            source.get("citation_id", ""): source
            for source in sources
            if source.get("citation_id")
        }
        cited_ids = tuple(dict.fromkeys(_CITATION_PATTERN.findall(answer)))
        errors: list[str] = []

        if not cited_ids and not self._is_insufficiency_answer(answer):
            errors.append("missing_citation")

        unknown = tuple(
            citation_id
            for citation_id in cited_ids
            if citation_id not in source_by_citation
        )
        if unknown:
            errors.extend(f"unknown_citation:{citation_id}" for citation_id in unknown)

        if cited_ids:
            uncited_claims = self._uncited_claims(answer)
            if uncited_claims:
                errors.append("uncited_claim")

        known_cited_sources = [
            source_by_citation[citation_id]
            for citation_id in cited_ids
            if citation_id in source_by_citation
        ]
        if (
            known_cited_sources
            and not is_assistant_recall_question(question)
            and all(self._is_assistant_message(source) for source in known_cited_sources)
        ):
            errors.append("assistant_only_external_evidence")

        return CitationValidation(
            valid=not errors,
            cited_ids=cited_ids,
            errors=tuple(errors),
        )

    @staticmethod
    def _is_assistant_message(source: RetrievedSource) -> bool:
        return (
            source.get("source_type") == "message"
            and source.get("role") == "assistant"
        )

    @staticmethod
    def _is_insufficiency_answer(answer: str) -> bool:
        stripped = answer.strip()
        if not stripped:
            return False
        return any(pattern.search(stripped) for pattern in _INSUFFICIENT_ANSWER_PATTERNS)

    @classmethod
    def _uncited_claims(cls, answer: str) -> list[str]:
        sentences = re.split(r"(?<=[.!?])(?:\s+|$)|\n+", answer)
        claims = []
        for sentence in sentences:
            normalized = sentence.strip().lstrip("-*#> ").strip()
            if not normalized or normalized.endswith(":"):
                continue
            if len(re.findall(r"\b[\w'-]+\b", normalized)) < 3:
                continue
            if _CITATION_PATTERN.search(normalized):
                continue
            if cls._is_insufficiency_answer(normalized):
                continue
            claims.append(normalized)
        return claims


class RetrievalService:
    """Run candidate retrieval, trust filtering, ranking, and citation stages."""

    def __init__(
        self,
        document_index=None,
        message_index=None,
        store=None,
        grader: Grader = grade_document,
        citation_validator: CitationValidator | None = None,
        *,
        top_k_docs: int = TOP_K_DOCS,
        top_k_messages: int = TOP_K_MESSAGES,
        max_sources: int = MAX_CONTEXT_SOURCES,
        relevance_threshold: float = RELEVANCE_THRESHOLD,
    ):
        self.document_index = document_index or DocumentIndex()
        self.message_index = message_index or MessageIndex()
        self.store = store
        self.grader = grader
        self.citation_validator = citation_validator or CitationValidator()
        self.top_k_docs = top_k_docs
        self.top_k_messages = top_k_messages
        self.max_sources = max_sources
        self.relevance_threshold = relevance_threshold

    def retrieve_candidates(
        self,
        query: str,
        exclude_message_id: str = "",
    ) -> list[RetrievedSource]:
        """Retrieve independent document and message candidate pools."""

        document_sources = self.document_index.retrieve(
            query,
            n_results=self.top_k_docs,
        )
        message_sources = self.message_index.retrieve(
            query,
            n_results=self.top_k_messages,
            exclude_message_id=exclude_message_id or None,
        )
        return [dict(source) for source in document_sources + message_sources]

    def canonicalize_and_filter(
        self,
        sources: Iterable[RetrievedSource],
        question: str,
    ) -> list[RetrievedSource]:
        """Normalize provenance, remove malformed duplicates, and enforce trust.

        Assistant messages remain available for explicit assistant-recall
        questions. For other questions they are only retained when a document
        or user message is also present, so assistant-only memory can never
        establish an external fact.
        """

        canonical: list[RetrievedSource] = []
        seen: set[tuple[str, str]] = set()
        for source in sources:
            normalized = self._canonical_source(source)
            if normalized is None:
                continue
            if (
                normalized["source_type"] == "message"
                and self.store is not None
                and not self._is_completed_canonical_message(normalized["source_id"])
            ):
                continue
            identity = (
                normalized["source_type"],
                normalized["source_id"],
            )
            if identity in seen:
                continue
            seen.add(identity)
            canonical.append(normalized)

        if is_assistant_recall_question(question):
            return canonical

        has_trusted_evidence = any(
            not CitationValidator._is_assistant_message(source)
            for source in canonical
        )
        if not has_trusted_evidence:
            return [
                source
                for source in canonical
                if not CitationValidator._is_assistant_message(source)
            ]
        return canonical

    def grade_and_rank(
        self,
        sources: Iterable[RetrievedSource],
        question: str,
        limit: int | None = None,
    ) -> tuple[list[RetrievedSource], float]:
        """Grade, threshold, and rank sources without diluting strong evidence."""

        graded: list[RetrievedSource] = []
        for source in sources:
            scored_source = dict(source)
            score = self._grade(source["content"], question)
            scored_source["score"] = score
            if score >= self.relevance_threshold:
                graded.append(scored_source)

        ranked = sorted(
            graded,
            key=lambda source: (
                -source["score"],
                source.get("distance", math.inf),
                source["source_type"],
                source["source_id"],
            ),
        )
        selected = ranked[: self.max_sources if limit is None else max(0, limit)]
        relevance_score = (
            sum(source["score"] for source in selected) / len(selected)
            if selected
            else 0.0
        )
        return selected, relevance_score

    def assign_citations(
        self,
        sources: Iterable[RetrievedSource],
    ) -> list[RetrievedSource]:
        """Return copied sources with stable, type-specific citation IDs."""

        counters = {"document": 0, "message": 0}
        prefixes = {"document": "D", "message": "M"}
        cited: list[RetrievedSource] = []
        for source in sources:
            cited_source = dict(source)
            source_type = cited_source["source_type"]
            counters[source_type] += 1
            cited_source["citation_id"] = (
                f"{prefixes[source_type]}{counters[source_type]}"
            )
            cited.append(cited_source)
        return cited

    def retrieve(
        self,
        query: str,
        question: str,
        exclude_message_id: str = "",
    ) -> RetrievalResult:
        """Execute all retrieval stages and return selected cited evidence."""

        candidates = self.retrieve_candidates(query, exclude_message_id)
        canonical = self.canonicalize_and_filter(candidates, question)
        selected, relevance_score = self.grade_and_rank(canonical, question)
        cited = self.assign_citations(selected)
        return RetrievalResult(
            candidate_sources=candidates,
            sources=cited,
            relevance_score=relevance_score,
            sufficient=bool(cited),
        )

    def validate_citations(
        self,
        answer: str,
        sources: Sequence[RetrievedSource],
        question: str = "",
    ) -> CitationValidation:
        return self.citation_validator.validate(answer, sources, question)

    def _is_completed_canonical_message(self, message_id: str) -> bool:
        message = self.store.get_message(message_id)
        return bool(message and message.get("status") == "completed")

    def _grade(self, content: str, question: str) -> float:
        grader = self.grader
        if callable(grader):
            raw_score = grader(content, question)
        else:
            raw_score = grader.grade(content, question)
        try:
            score = float(raw_score)
        except (TypeError, ValueError):
            return 0.0
        return score if math.isfinite(score) else 0.0

    @staticmethod
    def _canonical_source(source: RetrievedSource) -> RetrievedSource | None:
        source_type = str(source.get("source_type", "")).strip().lower()
        source_id = str(source.get("source_id", "")).strip()
        content = str(source.get("content", "")).strip()
        if source_type not in {"document", "message"} or not source_id or not content:
            return None

        normalized = dict(source)
        normalized["source_type"] = source_type
        normalized["source_id"] = source_id
        normalized["content"] = content
        normalized["excerpt"] = str(source.get("excerpt") or content[:240])
        normalized["citation_id"] = ""
        normalized["score"] = 0.0
        try:
            distance = float(source.get("distance", math.inf))
        except (TypeError, ValueError):
            distance = math.inf
        normalized["distance"] = distance if math.isfinite(distance) else math.inf

        if source_type == "message":
            role = str(source.get("role", "")).strip().lower()
            if role not in {"user", "assistant"}:
                return None
            normalized["role"] = role
        return normalized
