"""Deterministic information-retrieval metrics."""


def recall_at_k(ranked_ids: list[str], expected_ids: list[str], k: int) -> float:
    if not expected_ids:
        raise ValueError("Recall@k requires at least one expected source")
    retrieved = set(ranked_ids[:k])
    expected = set(expected_ids)
    return len(retrieved.intersection(expected)) / len(expected)


def reciprocal_rank(ranked_ids: list[str], expected_ids: list[str]) -> float:
    expected = set(expected_ids)
    if not expected:
        raise ValueError("MRR requires at least one expected source")
    for rank, source_id in enumerate(ranked_ids, start=1):
        if source_id in expected:
            return 1.0 / rank
    return 0.0


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0
