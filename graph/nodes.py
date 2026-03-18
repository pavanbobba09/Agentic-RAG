"""
Node functions for the agent graph.
Each node is a plain function that takes state, does one thing, and returns updated fields.
"""

from graph.state import AgentState
from agents.query_rewriter import rewrite_query
from agents.relevance_grader import grade_documents
from agents.answer_generator import generate_answer
from agents.hallucination_checker import check_hallucination
from retriever.vectorstore import retrieve_documents


def query_rewriter_node(state: AgentState) -> dict:
    """
    Rewrite the query to be more retrieval-friendly.
    """
    question = state.get("question", state.get("rewritten_query", ""))
    rewritten = rewrite_query(question)

    return {
        "rewritten_query": rewritten,
        "retry_count": state.get("retry_count", 0) + 1
    }


def retriever_node(state: AgentState) -> dict:
    """
    Retrieve top K documents from ChromaDB.
    """
    query = state.get("rewritten_query", state["question"])
    documents = retrieve_documents(query)

    return {"documents": documents}


def relevance_grader_node(state: AgentState) -> dict:
    """
    Grade the relevance of retrieved documents.
    """
    documents = state["documents"]
    question = state["question"]

    score = grade_documents(documents, question)

    return {"relevance_score": score}


def answer_generator_node(state: AgentState) -> dict:
    """
    Generate answer using the retrieved documents.
    """
    question = state["question"]
    documents = state["documents"]

    answer = generate_answer(question, documents)

    return {"answer": answer}


def hallucination_checker_node(state: AgentState) -> dict:
    """
    Check if the answer is grounded in the documents.
    """
    answer = state["answer"]
    documents = state["documents"]

    is_grounded = check_hallucination(answer, documents)

    return {"is_grounded": is_grounded}


def finalize_answer_node(state: AgentState) -> dict:
    """
    Set the final answer to return to the user.
    """
    return {"final_answer": state["answer"]}


def give_up_node(state: AgentState) -> dict:
    """
    Return a message when the system cannot find relevant information.
    """
    return {"final_answer": "I could not find relevant information to answer your question."}
