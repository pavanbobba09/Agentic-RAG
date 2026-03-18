"""
Hallucination checker agent.
Checks if the answer is actually grounded in the source documents.
"""

from agents.base import llm, MODEL
from config import CHUNK_SIZE


def check_hallucination(answer, documents):
    """
    Check if every claim in the answer is supported by the documents.

    Args:
        answer: Generated answer to check
        documents: List of source documents

    Returns:
        Boolean indicating if answer is grounded (True) or hallucinated (False)
    """
    truncated_docs = [doc[:CHUNK_SIZE] for doc in documents]
    documents_text = "\n\n---\n\n".join([f"Document {i+1}:\n{doc}" for i, doc in enumerate(truncated_docs)])

    prompt = f"""You are a fact-checking expert. Your task is to determine if the answer below is fully supported by the provided documents.

Answer to check: {answer}

Source documents:
{documents_text}

Is every claim in the answer directly supported by the documents? Answer with only "YES" or "NO":"""

    response = llm.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
        max_tokens=10
    )

    result = response.choices[0].message.content.strip().upper()
    return result == "YES"
