"""
Assembles the LangGraph workflow.
Connects all nodes and edges to create the agent flow.
"""

from langgraph.graph import END, StateGraph

from graph.edges import route_after_grading, route_after_hallucination_check
from graph.nodes import (
    answer_generator_node,
    finalize_answer_node,
    give_up_node,
    hallucination_checker_node,
    query_rewriter_node,
    relevance_grader_node,
    retriever_node,
)
from graph.state import AgentState


def build_graph(
    retrieval_service=None,
    rewrite_fn=None,
    generate_fn=None,
    check_fn=None,
):
    """
    Build and compile the agent workflow graph.

    Returns:
        Compiled LangGraph workflow
    """
    workflow = StateGraph(AgentState)

    service = retrieval_service
    if service is None:
        from retriever.service import RetrievalService

        service = RetrievalService()

    workflow.add_node(
        "query_rewriter",
        lambda state: query_rewriter_node(state, rewrite_fn=rewrite_fn),
    )
    workflow.add_node(
        "retriever",
        lambda state: retriever_node(state, retrieval_service=service),
    )
    workflow.add_node(
        "relevance_grader",
        lambda state: relevance_grader_node(state, retrieval_service=service),
    )
    workflow.add_node(
        "answer_generator",
        lambda state: answer_generator_node(state, generate_fn=generate_fn),
    )
    workflow.add_node(
        "hallucination_checker",
        lambda state: hallucination_checker_node(
            state,
            retrieval_service=service,
            check_fn=check_fn,
        ),
    )
    workflow.add_node("finalize_answer", finalize_answer_node)
    workflow.add_node("give_up", give_up_node)

    workflow.set_entry_point("query_rewriter")

    workflow.add_edge("query_rewriter", "retriever")
    workflow.add_edge("retriever", "relevance_grader")

    workflow.add_conditional_edges(
        "relevance_grader",
        route_after_grading,
        {
            "query_rewriter": "query_rewriter",
            "give_up": "give_up",
            "answer_generator": "answer_generator"
        }
    )

    workflow.add_edge("answer_generator", "hallucination_checker")

    workflow.add_conditional_edges(
        "hallucination_checker",
        route_after_hallucination_check,
        {
            "retriever": "retriever",
            "finalize_answer": "finalize_answer",
            "give_up": "give_up",
        }
    )

    workflow.add_edge("finalize_answer", END)
    workflow.add_edge("give_up", END)

    return workflow.compile()
