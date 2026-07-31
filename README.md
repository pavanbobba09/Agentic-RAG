# Agentic RAG - Self-Correcting Document and Conversation Q&A

A local RAG assistant that retrieves from both indexed documents and your completed
conversation history. It grades source relevance, rewrites weak or contextual
queries, generates a cited answer, and checks that the answer is grounded.

The key difference from basic RAG: retrieval can use durable personal memory,
and the system self-corrects instead of confidently returning an unsupported answer.

## Features

- **Document Chunking**: Automatically splits large documents into smaller chunks for better retrieval precision
- **Query Rewriting**: Automatically improves user questions for better retrieval
- **Relevance Grading**: Scores retrieved documents and retries if they're not useful
- **Answer Generation**: Creates answers using only the retrieved documents
- **Hallucination Detection**: Verifies every claim is supported by source documents
- **Self-Correction**: Retries up to 3 times before giving up gracefully
- **Durable Conversation Memory**: Stores completed chat turns in local SQLite
- **Mixed Retrieval**: Searches document chunks and prior messages together
- **Cited Answers**: Labels document sources as `[D…]` and message sources as `[M…]`
- **Role-Aware Trust**: Does not treat an old assistant claim as an external fact
- **Deterministic Citation Validation**: Rejects missing, unknown, or untrusted citations before LLM judging
- **Reliable Index Delivery**: Uses a transactional SQLite outbox with retry and startup reconciliation
- **Injectable Architecture**: App, graph, stores, indexes, embeddings, and LLM clients can be replaced in tests
- **Offline Evaluation**: Publishes Recall@k, MRR, faithfulness, and relevance
- **Dual Endpoints**: Full agentic workflow (`/ask`) or simple fast RAG (`/ask-simple`)

## Tech Stack

- **LLM**: Groq (free API, fast inference)
- **Vector Database**: ChromaDB (local, no account needed)
- **Embeddings**: HuggingFace Sentence Transformers (runs on CPU)
- **Orchestration**: LangGraph
- **Backend**: FastAPI
- **Frontend**: Streamlit
- **Testing**: Pytest
- **Message Store**: SQLite (Python standard library)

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
│   ├── embeddings.py               # Lazy HuggingFace embeddings
│   ├── vectorstore.py              # Injectable document index
│   └── service.py                  # Staged retrieval, trust, ranking, citations
├── memory/
│   ├── store.py                    # Canonical SQLite conversation store
│   ├── indexing.py                 # Outbox delivery and reconciliation
│   └── vectorstore.py              # Injectable message Chroma index
├── evaluation/
│   ├── benchmark.jsonl             # Synthetic, publication-safe fixtures
│   ├── run.py                      # Isolated benchmark runner
│   └── results/                    # Markdown and JSON reports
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

The response creates and returns a `conversation_id`. Send it on later turns:

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{
    "question": "How does that compare with what I chose earlier?",
    "conversation_id": "returned-conversation-uuid"
  }'
```

The response includes `sources`, `message_id`, `is_grounded`,
`relevance_score`, explicit retrieval/grounding counters, and
`memory_index_status`. A `pending` index status means the canonical SQLite turn
was saved and its durable outbox event will retry. Omitting `conversation_id`
remains backwards-compatible and starts a new conversation.

**Simple Fast RAG** (single LLM call, no retries):
```bash
curl -X POST http://localhost:8000/ask-simple \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the transformer architecture?"}'
```

`/ask-simple` remains document-only and does not write conversation memory.

### Conversation endpoints

```text
POST   /conversations
GET    /conversations
GET    /conversations/{conversation_id}/messages
DELETE /conversations/{conversation_id}
```

Deleting a conversation atomically records a vector-deletion event with the
SQLite deletion. Startup reconciliation repairs missing or orphaned vectors.
You can also force a complete rebuild from canonical SQLite history:

```bash
python -m memory.vectorstore
```

## How It Works

```
User question + recent conversation
      ↓
query_rewriter      # Resolves follow-up references into a standalone query
      ↓
candidate_retrieval # Independently fetches document and message candidates
      ↓
trust_filter        # Removes orphan/pending vectors and unsafe assistant-only evidence
      ↓
relevance_ranker    # Thresholds before ranking, preventing score dilution
      ↓
citation_assignment # Assigns stable [D…] and [M…] identifiers
      ↓
score < 3?  ──Yes──→  retry_count < 3?  ──Yes──→  back to query_rewriter
                              ↓ No
                        return "I could not find relevant information"
      ↓ No
answer_generator    # Generates a cited answer using only selected sources
      ↓
citation_validator      # Deterministically rejects missing/unknown/untrusted citations
      ↓
hallucination_checker   # Semantically checks supported, structurally valid claims
      ↓
grounded?  ──No──→  back to retriever (one more attempt)
      ↓ Yes
return final answer to user
```

Retrieval and grounding retries have separate limits, so no correction path can
loop indefinitely.

### Architecture boundaries

- `create_app(store, graph, message_index, indexing)` owns application
  dependencies instead of relying on mutable module globals.
- Chroma collections, embedding models, and Groq clients are initialized only
  on first use.
- `ConversationStore.complete_turn()` commits the completed pair and its outbox
  event in one SQLite transaction.
- `IndexingCoordinator` retries failed events and reconciles SQLite with Chroma
  at application startup.
- `RetrievalService` is shared by the LangGraph workflow and evaluation runner.
  Its stages can be tested or replaced independently.

## Evaluation

The benchmark uses only synthetic messages and documents. Each case creates a
temporary SQLite database and ephemeral Chroma collections, so evaluation never
reads or changes `data/message_history.db` or `chroma_db/`.

Run the full benchmark:

```bash
python -m evaluation.run
```

This requires `GROQ_API_KEY` and writes GitHub-ready reports to
`evaluation/results/latest.md` and `evaluation/results/latest.json`.

Run deterministic candidate-retrieval metrics without LLM calls:

```bash
python -m evaluation.run --retrieval-only
```

The retrieval-only report labels its stage as `candidate_distance` and leaves
LLM-judged metrics as `not run`. A full run uses the production-ranked retrieval
service and publishes Recall@5, MRR, faithfulness, and answer relevance
individually rather than combining them into an opaque score.

## Configuration

All configuration is in [config.py](config.py):

```python
MAX_RETRIES = 3                      # How many times to retry bad retrieval
MAX_GROUNDING_RETRIES = 2            # Bound unsupported-answer retries
TOP_K_DOCS = 5                       # How many docs to retrieve each time
TOP_K_MESSAGES = 5                   # How many historical turns to retrieve
RELEVANCE_THRESHOLD = 3.0            # Below this score, retrieval failed
GROQ_MODEL = "openai/gpt-oss-20b"    # Groq production model to use
EMBEDDING_MODEL = "all-MiniLM-L6-v2" # HuggingFace embedding model
CHUNK_SIZE = 1000                    # Characters per chunk
CHUNK_OVERLAP = 200                  # Overlapping characters between chunks
```

`GROQ_MODEL`, `EVAL_JUDGE_MODEL`, `EMBEDDING_MODEL`, `CHROMA_PATH`,
`MESSAGE_DB_PATH`, and `DOCS_PATH` can also be overridden with environment
variables.

## Local data and privacy

- Completed turns are stored in `data/message_history.db`.
- Pending and failed messages are never placed in the message vector index.
- Deleted or non-completed canonical messages are filtered even if a stale vector exists.
- The SQLite database, its journal files, and Chroma storage are gitignored.
- Published evaluation reports contain synthetic fixture identifiers and metrics,
  not local message text.

## Testing

```bash
pytest tests/ -v
```

The permanent suite covers storage, outbox retry/reconciliation, retrieval
stages, citation/trust enforcement, API failures and CRUD, graph termination,
evaluation isolation, and repeated-run stability.

## Development Guidelines



Key principles:
- One node = one job
- Short functions (max 20 lines)
- Obvious variable names
- No nested logic
- Comments explain why, not what
