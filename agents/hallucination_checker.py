"""
Hallucination checker agent.
Checks if the answer is actually grounded in the source documents.
"""

from agents.answer_generator import _normalize_sources
from agents.base import MODEL, get_llm
from config import CHUNK_SIZE
from retriever.models import source_label


def check_hallucination(answer, documents, question="", client=None):
    """
    Check if every claim in the answer is supported by the documents.

    Args:
        answer: Generated answer to check
        documents: List of source documents

    Returns:
        Boolean indicating if answer is grounded (True) or hallucinated (False)
    """
    sources = _normalize_sources(documents)
    documents_text = "\n\n---\n\n".join(
        f"{source_label(source)}\n{source['content'][:CHUNK_SIZE]}"
        for source in sources
    )

    prompt = f"""Determine whether the answer is fully supported by the supplied sources.
Check that every factual claim has a valid inline citation and that the cited source supports it.
A prior assistant message may support what the assistant previously said, but it cannot by itself
validate an external factual claim.

Answer to check: {answer}

Sources:
{documents_text}

Is every claim in the answer directly supported by the documents? Answer with only "YES" or "NO":"""

    response = (client or get_llm()).chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
        max_tokens=10
    )

    result = response.choices[0].message.content.strip().upper()
    return result == "YES"
