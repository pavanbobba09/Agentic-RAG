"""
Query rewriter agent.
Improves the user question to make it more retrieval-friendly.
"""

from agents.base import MODEL, get_llm


def rewrite_query(question, recent_messages=None, client=None):
    """
    Rewrite the user question to be more specific and retrieval-friendly.

    Args:
        question: Original user question

    Returns:
        Rewritten query string
    """
    recent_messages = recent_messages or []
    history = "\n".join(
        f"{message['role']}: {message['content']}" for message in recent_messages
    )
    history_section = history or "(no recent conversation)"

    prompt = f"""You rewrite follow-up questions into concise, standalone semantic-search queries.
Use the recent conversation only to resolve references such as "it", "that", or "last time".
Do not answer the question and do not add facts that are absent from the question or history.

Recent conversation:
{history_section}

Current question: {question}

Standalone retrieval query:"""

    response = (client or get_llm()).chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
        max_tokens=100
    )

    return response.choices[0].message.content.strip()
