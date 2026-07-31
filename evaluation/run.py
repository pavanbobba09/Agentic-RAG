"""Run the synthetic conversational-memory RAG benchmark."""

import argparse
import json
import os
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import chromadb

from agents.answer_generator import generate_answer
from config import EMBEDDING_MODEL, EVAL_JUDGE_MODEL, GROQ_MODEL
from evaluation.judge import judge_answer
from evaluation.metrics import mean, recall_at_k, reciprocal_rank
from evaluation.report import write_reports
from memory.store import ConversationStore
from memory.vectorstore import MessageIndex
from retriever.embeddings import get_embeddings
from retriever.service import RetrievalService
from retriever.vectorstore import DocumentIndex

DEFAULT_DATASET = Path(__file__).with_name("benchmark.jsonl")
DEFAULT_OUTPUT_DIR = Path(__file__).with_name("results")


def load_cases(dataset_path: str) -> list[dict]:
    lines = Path(dataset_path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def run_benchmark(
    dataset_path: str = str(DEFAULT_DATASET),
    output_dir: str = str(DEFAULT_OUTPUT_DIR),
    retrieval_k: int = 5,
    retrieval_only: bool = False,
) -> dict:
    if not retrieval_only and not os.getenv("GROQ_API_KEY"):
        raise RuntimeError(
            "GROQ_API_KEY is required for answer evaluation. "
            "Use --retrieval-only to run deterministic retrieval metrics."
        )

    case_results = [
        _run_case(case, retrieval_k, retrieval_only)
        for case in load_cases(dataset_path)
    ]
    report = _build_report(case_results, retrieval_k, retrieval_only)
    write_reports(report, output_dir)
    return report


def _run_case(case: dict, retrieval_k: int, retrieval_only: bool) -> dict:
    with tempfile.TemporaryDirectory(prefix="agentic-rag-eval-") as temp_dir:
        client = chromadb.EphemeralClient()
        safe_case_id = case["id"].replace("_", "-")
        collection_suffix = uuid4().hex[:8]
        document_collection = client.get_or_create_collection(
            f"documents-{safe_case_id}-{collection_suffix}"
        )
        message_collection = client.get_or_create_collection(
            f"messages-{safe_case_id}-{collection_suffix}"
        )
        store = ConversationStore(str(Path(temp_dir) / "messages.db"))
        document_index = DocumentIndex(
            collection=document_collection,
            embedder=get_embeddings,
        )
        message_index = MessageIndex(
            collection=message_collection,
            embedder=get_embeddings,
        )
        retrieval_service = RetrievalService(
            document_index=document_index,
            message_index=message_index,
            store=store,
            max_sources=retrieval_k,
        )

        id_mapping = _seed_messages(case, store, message_index)
        _seed_documents(case, document_collection)
        expected_ids = [
            id_mapping.get(source_id, source_id)
            for source_id in case["expected_source_ids"]
        ]

        if retrieval_only:
            candidates = retrieval_service.retrieve_candidates(
                case["retrieval_query"]
            )
            filtered = retrieval_service.canonicalize_and_filter(
                candidates,
                case["question"],
            )
            ranked_sources = sorted(
                filtered,
                key=lambda source: source["distance"],
            )[:retrieval_k]
            ranked_sources = retrieval_service.assign_citations(ranked_sources)
        else:
            retrieval_result = retrieval_service.retrieve(
                case["retrieval_query"],
                case["question"],
            )
            ranked_sources = retrieval_result.sources[:retrieval_k]
        ranked_ids = [source["source_id"] for source in ranked_sources]

        retrieval_metrics = {"recall_at_k": None, "mrr": None}
        if expected_ids:
            retrieval_metrics = {
                "recall_at_k": recall_at_k(
                    ranked_ids,
                    expected_ids,
                    retrieval_k,
                ),
                "mrr": reciprocal_rank(ranked_ids, expected_ids),
            }

        answer_metrics = {"faithfulness": None, "answer_relevance": None}
        if not retrieval_only:
            answer = generate_answer(case["question"], ranked_sources)
            answer_metrics = judge_answer(
                case["question"],
                answer,
                case["reference_answer"],
                ranked_sources,
            )

        return {
            "id": case["id"],
            "category": case["category"],
            "ranked_source_ids": [
                _fixture_id(source_id, id_mapping) for source_id in ranked_ids
            ],
            **retrieval_metrics,
            **answer_metrics,
        }


def _seed_messages(case: dict, store, message_index) -> dict[str, str]:
    messages = case.get("messages", [])
    if not messages:
        return {}
    conversation = store.create_conversation(f"Fixture {case['id']}")
    mapping = {}
    stored_messages = []
    for fixture in messages:
        message = store.add_message(
            conversation["id"],
            fixture["role"],
            fixture["content"],
            status="completed",
        )
        mapping[fixture["id"]] = message["id"]
        stored_messages.append(message)
    message_index.index(stored_messages)
    return mapping


def _seed_documents(case: dict, collection) -> None:
    documents = case.get("documents", [])
    if not documents:
        return
    contents = [document["content"] for document in documents]
    embeddings = get_embeddings(contents)
    collection.upsert(
        ids=[document["id"] for document in documents],
        documents=contents,
        embeddings=embeddings.tolist(),
        metadatas=[
            {"filename": document.get("filename", "fixture.txt")}
            for document in documents
        ],
    )


def _fixture_id(source_id: str, mapping: dict[str, str]) -> str:
    reverse_mapping = {actual: fixture for fixture, actual in mapping.items()}
    return reverse_mapping.get(source_id, source_id)


def _build_report(case_results: list[dict], retrieval_k: int, retrieval_only: bool) -> dict:
    metric_names = ["recall_at_k", "mrr", "faithfulness", "answer_relevance"]
    categories = sorted({result["category"] for result in case_results})
    aggregate = {
        metric: _average_present(case_results, metric) for metric in metric_names
    }
    category_metrics = {
        category: {
            metric: _average_present(
                [result for result in case_results if result["category"] == category],
                metric,
            )
            for metric in metric_names
        }
        for category in categories
    }
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "case_count": len(case_results),
        "retrieval_only": retrieval_only,
        "configuration": {
            "retrieval_k": retrieval_k,
            "retrieval_stage": (
                "candidate_distance" if retrieval_only else "production_ranked"
            ),
            "embedding_model": EMBEDDING_MODEL,
            "answer_model": GROQ_MODEL,
            "judge_model": EVAL_JUDGE_MODEL,
        },
        "aggregate_metrics": aggregate,
        "category_metrics": category_metrics,
        "cases": case_results,
    }


def _average_present(results: list[dict], metric: str):
    values = [result[metric] for result in results if result[metric] is not None]
    return mean(values) if values else None


def _git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--retrieval-k", type=int, default=5)
    parser.add_argument("--retrieval-only", action="store_true")
    args = parser.parse_args()
    report = run_benchmark(
        dataset_path=args.dataset,
        output_dir=args.output_dir,
        retrieval_k=args.retrieval_k,
        retrieval_only=args.retrieval_only,
    )
    print(json.dumps(report["aggregate_metrics"], indent=2))


if __name__ == "__main__":
    main()
