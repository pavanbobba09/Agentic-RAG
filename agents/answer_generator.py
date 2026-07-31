"""
Answer generator agent.
Generates the final answer using only the retrieved documents.
"""

from agents.base import MODEL, get_llm
from config import CHUNK_SIZE
from retriever.models import source_label


def generate_answer(question, documents, client=None):
    """
    Generate an answer to the question using only information from the documents.

    Args:
        question: User question
        documents: List of retrieved document strings

    Returns:
        Generated answer string
    """
    sources = _normalize_sources(documents)
    context_sections = [
        f"{source_label(source)}\n{source['content'][:CHUNK_SIZE]}"
        for source in sources
    ]
    documents_text = "\n\n---\n\n".join(context_sections)

    prompt = f"""You are an expert assistant. Answer using ONLY the supplied sources.
Every factual claim must include one or more matching inline citations such as [D1] or [M1].

Trust policy:
- Documents and prior user messages may establish facts.
- A prior assistant message may be quoted to answer what the assistant previously said.
- A prior assistant message alone must not establish an external fact; corroborate it with a document or user message.
- If the sources are insufficient, say so clearly instead of using outside knowledge.

Question: {question}

Sources:
{documents_text}

Answer:"""

    response = (client or get_llm()).chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        max_tokens=500
    )

    return response.choices[0].message.content.strip()


def _normalize_sources(items):
    """Accept legacy string documents as well as structured sources."""
    sources = []
    for index, item in enumerate(items):
        if isinstance(item, str):
            sources.append(
                {
                    "citation_id": f"D{index + 1}",
                    "source_type": "document",
                    "source_id": f"legacy_{index}",
                    "content": item,
                    "excerpt": item[:240],
                    "score": 0.0,
                    "distance": 0.0,
                    "filename": "document",
                }
            )
        else:
            sources.append(item)
    return sources
