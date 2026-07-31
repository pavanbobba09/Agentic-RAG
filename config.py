"""
Configuration file for Agentic RAG system.
All default values are defined here - never hardcode these elsewhere.
"""

import os

MAX_RETRIES = 3
MAX_GROUNDING_RETRIES = 2
TOP_K_DOCS = 5
TOP_K_MESSAGES = 5
MAX_CONTEXT_SOURCES = 8
RELEVANCE_THRESHOLD = 3.0
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
EVAL_JUDGE_MODEL = os.getenv("EVAL_JUDGE_MODEL", GROQ_MODEL)
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
CHROMA_PATH = os.getenv("CHROMA_PATH", "chroma_db/")
MESSAGE_DB_PATH = os.getenv("MESSAGE_DB_PATH", "data/message_history.db")
DOCS_PATH = os.getenv("DOCS_PATH", "data/documents/")
RECENT_MESSAGES_LIMIT = 6

# document chunking for better retrieval
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
