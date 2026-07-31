"""Tests for deterministic evaluation metrics and safe report output."""

import json
import os
import subprocess
import sys

import numpy as np
import pytest

from evaluation import run as evaluation_run
from evaluation.judge import _parse_json_object
from evaluation.metrics import recall_at_k, reciprocal_rank
from evaluation.report import write_reports


def test_retrieval_metrics():
    ranked = ["noise", "expected-1", "expected-2"]
    expected = ["expected-1", "expected-2"]

    assert recall_at_k(ranked, expected, 2) == 0.5
    assert reciprocal_rank(ranked, expected) == 0.5

    with pytest.raises(ValueError):
        recall_at_k(ranked, [], 2)


def test_judge_json_parser_accepts_fenced_output():
    result = _parse_json_object(
        '```json\n{"faithfulness": 1, "answer_relevance": 0.75}\n```'
    )
    assert result["answer_relevance"] == 0.75


def test_report_contains_metrics_but_not_message_text(tmp_path):
    report = {
        "generated_at": "2026-01-01T00:00:00+00:00",
        "git_commit": "abc123",
        "case_count": 1,
        "configuration": {
            "retrieval_k": 5,
            "embedding_model": "fixture",
            "answer_model": "fixture",
            "judge_model": "fixture",
        },
        "aggregate_metrics": {
            "recall_at_k": 1.0,
            "mrr": 1.0,
            "faithfulness": None,
            "answer_relevance": None,
        },
        "category_metrics": {
            "message-only": {
                "recall_at_k": 1.0,
                "mrr": 1.0,
                "faithfulness": None,
                "answer_relevance": None,
            }
        },
        "cases": [
            {
                "id": "fixture",
                "category": "message-only",
                "ranked_source_ids": ["m1"],
                "recall_at_k": 1.0,
                "mrr": 1.0,
                "faithfulness": None,
                "answer_relevance": None,
            }
        ],
    }

    markdown_path, json_path = write_reports(report, str(tmp_path))
    assert "Recall@5" in markdown_path.read_text()
    parsed = json.loads(json_path.read_text())
    assert parsed["aggregate_metrics"]["mrr"] == 1.0


def test_importing_evaluation_does_not_touch_configured_chroma(tmp_path):
    chroma_path = tmp_path / "private-chroma"
    environment = {
        **os.environ,
        "CHROMA_PATH": str(chroma_path),
        "PYTHONPATH": os.getcwd(),
    }
    subprocess.run(
        [sys.executable, "-c", "import evaluation.run"],
        check=True,
        cwd=os.getcwd(),
        env=environment,
    )
    assert not chroma_path.exists()


def test_retrieval_benchmark_is_stable_twice_in_one_process(
    monkeypatch,
    tmp_path,
):
    def fake_embeddings(texts):
        vectors = []
        for text in texts:
            lowered = text.lower()
            vectors.append(
                [
                    float("postgresql" in lowered),
                    float("database" in lowered),
                    float(len(text) % 17) / 17,
                ]
            )
        return np.array(vectors)

    dataset = tmp_path / "benchmark.jsonl"
    dataset.write_text(
        json.dumps(
            {
                "id": "memory",
                "category": "message-only",
                "question": "Which database?",
                "retrieval_query": "preferred database PostgreSQL",
                "messages": [
                    {
                        "id": "m_database",
                        "role": "user",
                        "content": "My preferred database is PostgreSQL.",
                    }
                ],
                "documents": [],
                "expected_source_ids": ["m_database"],
                "reference_answer": "PostgreSQL.",
            }
        )
        + "\n"
    )
    monkeypatch.setattr(evaluation_run, "get_embeddings", fake_embeddings)

    first = evaluation_run.run_benchmark(
        str(dataset),
        str(tmp_path / "first"),
        retrieval_only=True,
    )
    second = evaluation_run.run_benchmark(
        str(dataset),
        str(tmp_path / "second"),
        retrieval_only=True,
    )

    assert first["aggregate_metrics"] == second["aggregate_metrics"]
    assert first["cases"] == second["cases"]
