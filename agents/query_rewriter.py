"""
Query rewriter agent.
Improves the user question to make it more retrieval-friendly.
"""

from agents.base import llm, MODEL


def rewrite_query(question):
    """
    Rewrite the user question to be more specific and retrieval-friendly.

    Args:
        question: Original user question

    Returns:
        Rewritten query string
    """
    prompt = f"""You are a query rewriting expert. Your task is to rewrite the following question to make it more specific and better suited for document retrieval.

Original question: {question}

Rewritten question (be concise and specific):"""

    response = llm.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
        max_tokens=100
    )

    return response.choices[0].message.content.strip()
