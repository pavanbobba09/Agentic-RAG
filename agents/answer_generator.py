"""
Answer generator agent.
Generates the final answer using only the retrieved documents.
"""

from agents.base import llm, MODEL
from config import CHUNK_SIZE


def generate_answer(question, documents):
    """
    Generate an answer to the question using only information from the documents.

    Args:
        question: User question
        documents: List of retrieved document strings

    Returns:
        Generated answer string
    """
    truncated_docs = [doc[:CHUNK_SIZE] for doc in documents]
    documents_text = "\n\n---\n\n".join([f"Document {i+1}:\n{doc}" for i, doc in enumerate(truncated_docs)])

    prompt = f"""You are an expert assistant. Answer the following question using ONLY the information provided in the documents below. Do not use any external knowledge.

If the documents do not contain enough information to answer the question, say so clearly.

Question: {question}

Documents:
{documents_text}

Answer:"""

    response = llm.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        max_tokens=500
    )

    return response.choices[0].message.content.strip()
