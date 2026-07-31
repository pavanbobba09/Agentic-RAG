"""LLM judging for answer faithfulness and relevance."""

import json

from agents.base import get_llm
from config import EVAL_JUDGE_MODEL
from retriever.models import source_label


def judge_answer(
    question: str,
    answer: str,
    reference_answer: str,
    sources: list[dict],
    client=None,
) -> dict[str, float]:
    source_text = "\n\n".join(
        f"{source_label(source)}\n{source['content']}" for source in sources
    )
    prompt = f"""Score an answer for a RAG evaluation.

Question: {question}
Reference answer: {reference_answer}
Candidate answer: {answer}

Retrieved sources:
{source_text}

Return one JSON object with numeric values from 0.0 to 1.0:
- faithfulness: every candidate claim is supported by the retrieved sources.
- answer_relevance: the candidate directly and sufficiently answers the question.

Return JSON only."""
    response = (client or get_llm()).chat.completions.create(
        model=EVAL_JUDGE_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=100,
    )
    raw_result = response.choices[0].message.content.strip()
    scores = _parse_json_object(raw_result)
    return {
        "faithfulness": _normalize(scores["faithfulness"]),
        "answer_relevance": _normalize(scores["answer_relevance"]),
    }


def _normalize(value) -> float:
    return max(0.0, min(1.0, float(value)))


def _parse_json_object(value: str) -> dict:
    start = value.find("{")
    end = value.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("Evaluation judge did not return a JSON object")
    return json.loads(value[start : end + 1])
