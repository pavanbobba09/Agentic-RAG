"""Safe JSON and Markdown report generation."""

import json
from pathlib import Path


def write_reports(report: dict, output_dir: str) -> tuple[Path, Path]:
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    json_path = destination / "latest.json"
    markdown_path = destination / "latest.md"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    markdown_path.write_text(_render_markdown(report), encoding="utf-8")
    return markdown_path, json_path


def _render_markdown(report: dict) -> str:
    metrics = report["aggregate_metrics"]
    rows = [
        "# Conversational-Memory RAG Evaluation",
        "",
        f"- Generated: `{report['generated_at']}`",
        f"- Git commit: `{report['git_commit']}`",
        f"- Embedding model: `{report['configuration']['embedding_model']}`",
        f"- Answer model: `{report['configuration']['answer_model']}`",
        f"- Judge model: `{report['configuration']['judge_model']}`",
        f"- Retrieval stage: `{report['configuration'].get('retrieval_stage', 'unknown')}`",
        f"- Cases: `{report['case_count']}`",
        "",
        "## Aggregate metrics",
        "",
        "| Metric | Score |",
        "| --- | ---: |",
        f"| Recall@{report['configuration']['retrieval_k']} | {_score(metrics['recall_at_k'])} |",
        f"| MRR | {_score(metrics['mrr'])} |",
        f"| Faithfulness | {_score(metrics['faithfulness'])} |",
        f"| Answer relevance | {_score(metrics['answer_relevance'])} |",
        "",
        "## Results by category",
        "",
        "| Category | Recall@k | MRR | Faithfulness | Answer relevance |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for category, category_metrics in report["category_metrics"].items():
        rows.append(
            "| "
            + " | ".join(
                [
                    category,
                    _score(category_metrics["recall_at_k"]),
                    _score(category_metrics["mrr"]),
                    _score(category_metrics["faithfulness"]),
                    _score(category_metrics["answer_relevance"]),
                ]
            )
            + " |"
        )

    rows.extend(
        [
            "",
            (
                "The benchmark contains synthetic fixtures only. Reports contain "
                "aggregate metrics and fixture identifiers, never local conversation text."
            ),
            "",
        ]
    )
    return "\n".join(rows)


def _score(value) -> str:
    return "not run" if value is None else f"{value:.3f}"
