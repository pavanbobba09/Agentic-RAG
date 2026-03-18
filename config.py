"""
Configuration file for Agentic RAG system.
All default values are defined here - never hardcode these elsewhere.
"""

MAX_RETRIES = 3
TOP_K_DOCS = 5
RELEVANCE_THRESHOLD = 3.0
GROQ_MODEL = "llama3-8b-8192"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
CHROMA_PATH = "chroma_db/"
DOCS_PATH = "data/documents/"

# document chunking for better retrieval
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
