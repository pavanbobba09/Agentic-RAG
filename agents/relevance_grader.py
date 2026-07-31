"""
Relevance grader agent.
Scores how useful each retrieved document is for answering the question.
"""

from agents.base import MODEL, get_llm


def grade_document(document, question, client=None):
    """
    Score a single document's relevance to the question on a scale of 1-5.

    Args:
        document: Document text to grade
        question: User question

    Returns:
        Relevance score (1-5)
    """
    prompt = f"""You are a relevance grading expert. Score how relevant this document is for answering the question.

Question: {question}

Document: {document[:500]}...

Rate the relevance on a scale of 1-5:
1 = Completely irrelevant
2 = Slightly relevant
3 = Moderately relevant
4 = Very relevant
5 = Extremely relevant and directly answers the question

Return only the number (1-5):"""

    response = (client or get_llm()).chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
        max_tokens=10
    )

    try:
        score = int(response.choices[0].message.content.strip())
        return max(1, min(5, score))
    except ValueError:
        return 1


def grade_documents(documents, question, client=None):
    """
    Score each document separately and return the average score.
    This prevents irrelevant docs from diluting the average.

    Args:
        documents: List of document strings
        question: User question

    Returns:
        Average relevance score across all documents
    """
    if not documents:
        return 0.0

    scores = [grade_document(doc, question, client=client) for doc in documents]
    return sum(scores) / len(scores)
