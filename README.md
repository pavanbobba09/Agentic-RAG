# Agentic RAG - Self-Correcting Document Q&A System

A document question-answering system that retrieves documents, grades their relevance, rewrites bad queries and retries, generates an answer, then checks if the answer is actually grounded in the source documents.

The key difference from basic RAG: if retrieval fails, the system self-corrects instead of giving a wrong answer confidently.

## Features

- **Document Chunking**: Automatically splits large documents into smaller chunks for better retrieval precision
- **Query Rewriting**: Automatically improves user questions for better retrieval
- **Relevance Grading**: Scores retrieved documents and retries if they're not useful
- **Answer Generation**: Creates answers using only the retrieved documents
- **Hallucination Detection**: Verifies every claim is supported by source documents
- **Self-Correction**: Retries up to 3 times before giving up gracefully
- **Dual Endpoints**: Full agentic workflow (`/ask`) or simple fast RAG (`/ask-simple`)

## Tech Stack

- **LLM**: Groq (free API, fast inference)
- **Vector Database**: ChromaDB (local, no account needed)
- **Embeddings**: HuggingFace Sentence Transformers (runs on CPU)
- **Orchestration**: LangGraph
- **Backend**: FastAPI
- **Frontend**: Streamlit
- **Testing**: Pytest

## Project Structure

```
agentic-rag/
├── main.py                         # FastAPI entry point
├── config.py                       # Configuration constants
├── requirements.txt
├── graph/
│   ├── state.py                    # Shared state object
│   ├── nodes.py                    # Agent step functions
│   ├── edges.py                    # Routing logic
│   └── builder.py                  # LangGraph assembly
├── agents/
│   ├── base.py                     # Shared LLM client
│   ├── query_rewriter.py
│   ├── relevance_grader.py
│   ├── answer_generator.py
│   └── hallucination_checker.py
├── retriever/
│   ├── embeddings.py               # HuggingFace embeddings
│   └── vectorstore.py              # ChromaDB setup
├── data/
│   └── documents/                  # Place your documents here
├── frontend/
│   └── app.py                      # Streamlit UI
└── tests/
```

## Setup

### 1. Clone and Install

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Set up Groq API Key

Get a free API key from [Groq](https://console.groq.com/).

```bash
# Copy the example environment file
cp .env.example .env

# Edit .env and add your Groq API key
# GROQ_API_KEY=your_actual_key_here
```

### 3. Add Documents

Place your documents (PDF, TXT, MD) in the `data/documents/` directory.

### 4. Index Documents

```bash
python retriever/vectorstore.py --docs data/documents/
```

This will:
- Read all PDF, TXT, and MD files from `data/documents/`
- Split them into overlapping chunks (1000 chars with 200 char overlap)
- Generate embeddings using HuggingFace Sentence Transformers
- Store everything in a local ChromaDB vector store at `chroma_db/`

**Note**: You need to re-index whenever you add new documents.

## Usage

### Option 1: Web Interface (Recommended)

1. Start the FastAPI backend:
```bash
uvicorn main:app --reload --port 8000
```

2. In another terminal, start the Streamlit frontend:
```bash
streamlit run frontend/app.py
```

3. Open your browser to `http://localhost:8501`

### Option 2: API Only

Start the backend:
```bash
uvicorn main:app --reload --port 8000
```

**Full Agentic Workflow** (with self-correction):
```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the transformer architecture?"}'
```

**Simple Fast RAG** (single LLM call, no retries):
```bash
curl -X POST http://localhost:8000/ask-simple \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the transformer architecture?"}'
```

## How It Works

```
User question
      ↓
query_rewriter      # Rewrites question to be retrieval-friendly
      ↓
retriever           # Fetches top 5 docs from ChromaDB
      ↓
relevance_grader    # Scores each doc 1-5, averages the scores
      ↓
score < 3?  ──Yes──→  retry_count < 3?  ──Yes──→  back to query_rewriter
                              ↓ No
                        return "I could not find relevant information"
      ↓ No
answer_generator    # Generates answer using only the retrieved docs
      ↓
hallucination_checker   # Checks every claim is supported by the docs
      ↓
grounded?  ──No──→  back to retriever (one more attempt)
      ↓ Yes
return final answer to user
```

Max retries is 3. After that the agent gives up gracefully — it never makes something up.

## Configuration

All configuration is in [config.py](config.py):

```python
MAX_RETRIES = 3                      # How many times to retry bad retrieval
TOP_K_DOCS = 5                       # How many docs to retrieve each time
RELEVANCE_THRESHOLD = 3.0            # Below this score, retrieval failed
GROQ_MODEL = "llama3-8b-8192"        # Groq model to use
EMBEDDING_MODEL = "all-MiniLM-L6-v2" # HuggingFace embedding model
CHUNK_SIZE = 1000                    # Characters per chunk
CHUNK_OVERLAP = 200                  # Overlapping characters between chunks
```

## Testing

```bash
pytest tests/ -v
```

## Development Guidelines

See [CLAUDE.md](CLAUDE.md) for detailed development guidelines and coding standards.

Key principles:
- One node = one job
- Short functions (max 20 lines)
- Obvious variable names
- No nested logic
- Comments explain why, not what

## License

MIT

## Contributing

Contributions are welcome! Please read [CLAUDE.md](CLAUDE.md) for coding standards before submitting a PR.
