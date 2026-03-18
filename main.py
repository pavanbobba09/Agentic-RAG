"""
FastAPI backend for the Agentic RAG system.
"""

import logging
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from graph.state import AgentState

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Agentic RAG API", version="1.0.0")

agent_graph = None


def get_agent_graph():
    """
    Lazy load the agent graph to avoid startup delays.
    """
    global agent_graph
    if agent_graph is None:
        logger.info("Building agent graph...")
        from graph.builder import agent_graph as graph
        agent_graph = graph
        logger.info("Agent graph built successfully")
    return agent_graph


class Question(BaseModel):
    question: str


class Answer(BaseModel):
    question: str
    answer: str
    retry_count: int
    relevance_score: float


@app.get("/")
def root():
    return {"message": "Agentic RAG API is running"}


@app.post("/ask", response_model=Answer)
def ask_question(question: Question):
    """
    Ask a question using the full agentic RAG workflow.
    Self-corrects with query rewriting, relevance grading, and hallucination checking.
    """
    logger.info(f"Received question: {question.question}")

    if not question.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    try:
        graph = get_agent_graph()
        logger.info("Running full agentic workflow...")

        initial_state = {
            "question": question.question,
            "rewritten_query": "",
            "documents": [],
            "relevance_score": 0.0,
            "answer": "",
            "is_grounded": False,
            "retry_count": 0,
            "final_answer": ""
        }

        result = graph.invoke(initial_state)
        logger.info("Agentic workflow completed")

        return Answer(
            question=question.question,
            answer=result.get("final_answer", "No answer generated"),
            retry_count=result.get("retry_count", 0),
            relevance_score=result.get("relevance_score", 0.0)
        )
    except ValueError as e:
        logger.error(f"Validation error: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))
    except ConnectionError as e:
        logger.error(f"Connection error: {str(e)}")
        raise HTTPException(status_code=503, detail="Service temporarily unavailable")
    except Exception as e:
        logger.error(f"Unexpected error: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error processing question: {str(e)}")


@app.post("/ask-simple", response_model=Answer)
def ask_question_simple(question: Question):
    """
    Ask a question using simple RAG (fast, no agentic features).
    Uses only 1 LLM call instead of multiple calls.
    Good for testing or when you want quick responses.
    """
    logger.info(f"Received simple question: {question.question}")

    if not question.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    try:
        logger.info("Using simple RAG workflow...")
        from graph.simple_workflow import simple_rag_workflow

        answer = simple_rag_workflow(question.question)
        logger.info("Simple RAG completed")

        return Answer(
            question=question.question,
            answer=answer,
            retry_count=0,
            relevance_score=5.0
        )
    except ValueError as e:
        logger.error(f"Validation error: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Error: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error processing question: {str(e)}")


@app.get("/health")
def health_check():
    return {"status": "healthy"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
