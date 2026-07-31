"""FastAPI application factory for the conversational Agentic RAG system."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from config import RECENT_MESSAGES_LIMIT
from memory.indexing import IndexingCoordinator
from memory.store import ConversationStore
from memory.vectorstore import MessageIndex
from retriever.models import public_source

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Question(BaseModel):
    question: str
    conversation_id: Optional[str] = None


class SourceResponse(BaseModel):
    citation_id: str
    source_type: str
    source_id: str
    excerpt: str
    score: float
    role: Optional[str] = None
    conversation_id: Optional[str] = None
    timestamp: Optional[str] = None
    filename: Optional[str] = None


class Answer(BaseModel):
    question: str
    answer: str
    retry_count: int
    retrieval_attempt_count: int = 0
    grounding_retry_count: int = 0
    relevance_score: float
    conversation_id: str = ""
    message_id: str = ""
    is_grounded: bool = False
    memory_index_status: str = "not_applicable"
    sources: list[SourceResponse] = Field(default_factory=list)


class ConversationCreate(BaseModel):
    title: Optional[str] = None


class ConversationResponse(BaseModel):
    id: str
    title: str
    created_at: str
    updated_at: str
    message_count: int = 0


class MessageResponse(BaseModel):
    id: str
    conversation_id: str
    role: str
    content: str
    status: str
    created_at: str


def create_app(
    store: Optional[ConversationStore] = None,
    graph=None,
    message_index: Optional[MessageIndex] = None,
    indexing: Optional[IndexingCoordinator] = None,
    reconcile_on_startup: bool = True,
) -> FastAPI:
    """Build an app with explicit, replaceable infrastructure dependencies."""
    conversation_store = store or ConversationStore()
    semantic_index = message_index or MessageIndex()
    coordinator = indexing or IndexingCoordinator(conversation_store, semantic_index)

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        if reconcile_on_startup:
            try:
                application.state.indexing.startup_sync()
            except Exception:
                logger.warning("Message-index startup reconciliation failed", exc_info=True)
        yield

    application = FastAPI(
        title="Agentic RAG API",
        version="2.0.0",
        lifespan=lifespan,
    )
    application.state.store = conversation_store
    application.state.message_index = semantic_index
    application.state.indexing = coordinator
    application.state.graph = graph

    @application.get("/")
    def root():
        return {"message": "Agentic RAG API is running"}

    @application.post("/conversations", response_model=ConversationResponse)
    def create_conversation(request: Optional[ConversationCreate] = None):
        title = request.title if request else None
        return conversation_store.create_conversation(title)

    @application.get("/conversations", response_model=list[ConversationResponse])
    def list_conversations():
        return conversation_store.list_conversations()

    @application.get(
        "/conversations/{conversation_id}/messages",
        response_model=list[MessageResponse],
    )
    def list_conversation_messages(conversation_id: str):
        _require_conversation(conversation_store, conversation_id)
        return conversation_store.list_messages(conversation_id)

    @application.delete("/conversations/{conversation_id}", status_code=204)
    def delete_conversation(conversation_id: str):
        _require_conversation(conversation_store, conversation_id)
        conversation_store.delete_conversation(conversation_id)
        coordinator.process_outbox()

    @application.post("/ask", response_model=Answer)
    def ask_question(question: Question, request: Request):
        if not question.question.strip():
            raise HTTPException(status_code=400, detail="Question cannot be empty")

        conversation = None
        pending_message = None
        auto_created = not bool(question.conversation_id)
        try:
            conversation = _resolve_conversation(conversation_store, question)
            pending_message = conversation_store.add_message(
                conversation["id"],
                "user",
                question.question,
                status="pending",
            )
            initial_state = _initial_state(
                conversation_store,
                conversation["id"],
                pending_message["id"],
                question.question,
            )
            result = _get_graph(request.app).invoke(initial_state)
            answer_text = result.get("final_answer", "No answer generated")
            _, assistant_message = conversation_store.complete_turn(
                pending_message["id"],
                answer_text,
            )
            index_summary = coordinator.process_outbox()

            return Answer(
                question=question.question,
                answer=answer_text,
                retry_count=result.get("retry_count", 0),
                retrieval_attempt_count=result.get("retrieval_attempt_count", 0),
                grounding_retry_count=result.get("grounding_retry_count", 0),
                relevance_score=result.get("relevance_score", 0.0),
                conversation_id=conversation["id"],
                message_id=assistant_message["id"],
                is_grounded=result.get("is_grounded", False),
                memory_index_status=_index_status(
                    conversation_store,
                    index_summary,
                ),
                sources=[
                    public_source(source)
                    for source in result.get("sources", [])
                ],
            )
        except HTTPException:
            raise
        except ValueError as exc:
            _handle_failed_turn(
                conversation_store,
                conversation,
                pending_message,
                auto_created,
            )
            logger.info("Request validation failed: %s", exc)
            raise HTTPException(status_code=400, detail="Invalid request")
        except ConnectionError:
            _handle_failed_turn(
                conversation_store,
                conversation,
                pending_message,
                auto_created,
            )
            logger.warning("Upstream connection failed", exc_info=True)
            raise HTTPException(status_code=503, detail="Service temporarily unavailable")
        except Exception:
            _handle_failed_turn(
                conversation_store,
                conversation,
                pending_message,
                auto_created,
            )
            logger.exception("Unexpected question-processing failure")
            raise HTTPException(status_code=500, detail="Error processing question")

    @application.post("/ask-simple", response_model=Answer)
    def ask_question_simple(question: Question):
        if not question.question.strip():
            raise HTTPException(status_code=400, detail="Question cannot be empty")
        try:
            from graph.simple_workflow import simple_rag_workflow

            answer = simple_rag_workflow(question.question)
            return Answer(
                question=question.question,
                answer=answer,
                retry_count=0,
                relevance_score=5.0,
                is_grounded=True,
            )
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid request")
        except Exception:
            logger.exception("Simple RAG request failed")
            raise HTTPException(status_code=500, detail="Error processing question")

    @application.get("/health")
    def health_check():
        return {"status": "healthy"}

    return application


def _get_graph(application: FastAPI):
    if application.state.graph is None:
        from graph.builder import build_graph
        from retriever.service import RetrievalService

        retrieval_service = RetrievalService(
            message_index=application.state.message_index,
            store=application.state.store,
        )
        application.state.graph = build_graph(
            retrieval_service=retrieval_service,
        )
    return application.state.graph


def _initial_state(store, conversation_id, message_id, question):
    return {
        "question": question,
        "conversation_id": conversation_id,
        "current_message_id": message_id,
        "recent_messages": store.recent_messages(
            conversation_id,
            RECENT_MESSAGES_LIMIT,
        ),
        "rewritten_query": "",
        "documents": [],
        "candidate_sources": [],
        "sources": [],
        "relevance_score": 0.0,
        "answer": "",
        "is_grounded": False,
        "retry_count": 0,
        "retrieval_retry_count": 0,
        "retrieval_attempt_count": 0,
        "grounding_retry_count": 0,
        "final_answer": "",
    }


def _resolve_conversation(store, question: Question) -> dict:
    if question.conversation_id:
        return _require_conversation(store, question.conversation_id)
    return store.create_conversation(question.question.strip()[:60])


def _require_conversation(store, conversation_id: str) -> dict:
    conversation = store.get_conversation(conversation_id)
    if not conversation:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return conversation


def _handle_failed_turn(store, conversation, message, auto_created):
    if message:
        try:
            store.set_message_status(message["id"], "failed")
        except Exception:
            logger.warning("Unable to mark failed message", exc_info=True)
    if auto_created and conversation:
        try:
            store.delete_conversation(
                conversation["id"],
                enqueue_index=False,
            )
        except Exception:
            logger.warning("Unable to clean up failed conversation", exc_info=True)


def _index_status(store, summary) -> str:
    failed = getattr(summary, "failed", 0)
    if failed or store.pending_outbox():
        return "pending"
    return "indexed"


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
