"""Focused tests for staged retrieval, trust policy, and citation validation."""

from copy import deepcopy

from retriever.service import CitationValidator, RetrievalService


def _document(source_id="d1", content="Approved database: PostgreSQL.", distance=0.2):
    return {
        "citation_id": "",
        "source_type": "document",
        "source_id": source_id,
        "content": content,
        "excerpt": content,
        "score": 0.0,
        "distance": distance,
        "filename": "architecture.md",
    }


def _message(
    source_id="m1",
    content="I selected PostgreSQL.",
    role="user",
    distance=0.1,
):
    return {
        "citation_id": "",
        "source_type": "message",
        "source_id": source_id,
        "content": content,
        "excerpt": content,
        "score": 0.0,
        "distance": distance,
        "role": role,
        "conversation_id": "c1",
        "timestamp": "2026-01-01T00:00:00+00:00",
    }


class FakeIndex:
    def __init__(self, sources):
        self.sources = sources
        self.calls = []

    def retrieve(self, query, n_results, **kwargs):
        self.calls.append((query, n_results, kwargs))
        return self.sources[:n_results]


class FakeStore:
    def __init__(self, messages):
        self.messages = messages

    def get_message(self, message_id):
        return self.messages.get(message_id)


def _service(documents=(), messages=(), grader=lambda content, question: 5, **kwargs):
    return RetrievalService(
        document_index=FakeIndex(list(documents)),
        message_index=FakeIndex(list(messages)),
        grader=grader,
        **kwargs,
    )


def test_retrieve_runs_indexes_and_preserves_provenance():
    document = _document()
    message = _message()
    service = _service(
        [document],
        [message],
        top_k_docs=3,
        top_k_messages=4,
    )

    result = service.retrieve("standalone query", "Which database?", "current-id")

    assert [source["citation_id"] for source in result.sources] == ["M1", "D1"]
    assert result.sources[0]["conversation_id"] == "c1"
    assert result.sources[1]["filename"] == "architecture.md"
    assert result.relevance_score == 5.0
    assert result.sufficient is True
    assert service.document_index.calls == [("standalone query", 3, {})]
    assert service.message_index.calls == [
        ("standalone query", 4, {"exclude_message_id": "current-id"})
    ]
    assert document["citation_id"] == ""
    assert message["citation_id"] == ""


def test_low_scores_are_filtered_before_sufficiency_is_calculated():
    sources = [
        _document("strong", "direct answer", 0.4),
        *[
            _document(f"weak-{index}", f"irrelevant {index}", 0.01)
            for index in range(7)
        ],
    ]

    service = _service(
        documents=sources,
        grader=lambda content, question: 5 if content == "direct answer" else 1,
        top_k_docs=8,
        max_sources=8,
        relevance_threshold=3,
    )

    result = service.retrieve("query", "question")

    assert [source["source_id"] for source in result.sources] == ["strong"]
    assert result.relevance_score == 5.0
    assert result.sufficient is True


def test_canonicalization_deduplicates_and_rejects_malformed_sources():
    original = _document(content="  canonical content  ")
    duplicate = deepcopy(original)
    malformed = {**_document("bad"), "source_type": "web"}
    service = _service()

    result = service.canonicalize_and_filter(
        [original, duplicate, malformed],
        "Which database?",
    )

    assert len(result) == 1
    assert result[0]["content"] == "canonical content"
    assert original["content"] == "  canonical content  "


def test_store_filters_orphan_and_non_completed_message_vectors():
    completed = _message("completed")
    pending = _message("pending")
    orphan = _message("orphan")
    store = FakeStore(
        {
            "completed": {"id": "completed", "status": "completed"},
            "pending": {"id": "pending", "status": "pending"},
        }
    )
    service = _service(store=store)

    result = service.canonicalize_and_filter(
        [completed, pending, orphan],
        "What did I select?",
    )

    assert [source["source_id"] for source in result] == ["completed"]


def test_assistant_only_memory_is_filtered_for_external_question():
    service = _service()

    external = service.canonicalize_and_filter(
        [_message(role="assistant")],
        "What is the PostgreSQL licensing model?",
    )
    recall = service.canonicalize_and_filter(
        [_message(role="assistant")],
        "What did you say about PostgreSQL?",
    )

    assert external == []
    assert [source["source_id"] for source in recall] == ["m1"]


def test_citation_assignment_is_stable_per_source_type_and_non_mutating():
    sources = [_document("d1"), _message("m1"), _document("d2")]
    service = _service()

    cited = service.assign_citations(sources)

    assert [source["citation_id"] for source in cited] == ["D1", "M1", "D2"]
    assert [source["citation_id"] for source in sources] == ["", "", ""]


def test_validator_rejects_missing_and_unknown_citations():
    validator = CitationValidator()
    sources = [{**_document(), "citation_id": "D1"}]

    missing = validator.validate("PostgreSQL is approved.", sources, "What is approved?")
    unknown = validator.validate(
        "PostgreSQL is approved [D99].",
        sources,
        "What is approved?",
    )

    assert missing.valid is False
    assert missing.errors == ("missing_citation",)
    assert unknown.valid is False
    assert unknown.errors == ("unknown_citation:D99",)


def test_validator_allows_uncited_insufficiency_answer():
    result = CitationValidator().validate(
        "I could not find enough information to answer that.",
        [],
        "What is approved?",
    )

    assert result.valid is True
    assert result.cited_ids == ()


def test_validator_enforces_assistant_evidence_trust_policy():
    assistant = {**_message(role="assistant"), "citation_id": "M1"}
    document = {**_document(), "citation_id": "D1"}
    validator = CitationValidator()

    external = validator.validate(
        "PostgreSQL is approved [M1].",
        [assistant],
        "Which database is approved?",
    )
    corroborated = validator.validate(
        "PostgreSQL is approved [M1][D1].",
        [assistant, document],
        "Which database is approved?",
    )
    recall = validator.validate(
        "I previously recommended PostgreSQL [M1].",
        [assistant],
        "What did you recommend earlier?",
    )

    assert external.valid is False
    assert external.errors == ("assistant_only_external_evidence",)
    assert corroborated.valid is True
    assert recall.valid is True


def test_validator_rejects_an_uncited_claim_after_a_cited_claim():
    document = {**_document(), "citation_id": "D1"}

    result = CitationValidator().validate(
        "PostgreSQL is approved [D1]. It is also the fastest option.",
        [document],
        "Which database is approved?",
    )

    assert result.valid is False
    assert "uncited_claim" in result.errors
