"""
Assembles the LangGraph workflow.
Connects all nodes and edges to create the agent flow.
"""

from langgraph.graph import StateGraph, END
from graph.state import AgentState
from graph.nodes import (
    query_rewriter_node,
    retriever_node,
    relevance_grader_node,
    answer_generator_node,
    hallucination_checker_node,
    finalize_answer_node,
    give_up_node
)
from graph.edges import route_after_grading, route_after_hallucination_check


def build_graph():
    """
    Build and compile the agent workflow graph.

    Returns:
        Compiled LangGraph workflow
    """
    workflow = StateGraph(AgentState)

    workflow.add_node("query_rewriter", query_rewriter_node)
    workflow.add_node("retriever", retriever_node)
    workflow.add_node("relevance_grader", relevance_grader_node)
    workflow.add_node("answer_generator", answer_generator_node)
    workflow.add_node("hallucination_checker", hallucination_checker_node)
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
            "finalize_answer": "finalize_answer"
        }
    )

    workflow.add_edge("finalize_answer", END)
    workflow.add_edge("give_up", END)

    return workflow.compile()


agent_graph = build_graph()
