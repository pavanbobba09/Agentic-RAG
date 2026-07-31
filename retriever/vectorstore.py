"""
ChromaDB setup for local vector storage.
Handles document indexing and retrieval with chunking.
"""

from functools import lru_cache
from pathlib import Path

import chromadb
from pypdf import PdfReader

from config import CHROMA_PATH, CHUNK_OVERLAP, CHUNK_SIZE, DOCS_PATH, TOP_K_DOCS
from retriever.embeddings import get_embeddings
from retriever.models import RetrievedSource


@lru_cache(maxsize=4)
def get_document_collection(path=CHROMA_PATH):
    """Open the persistent document collection only when it is first used."""
    client = chromadb.PersistentClient(path=path)
    return client.get_or_create_collection("documents")


class DocumentIndex:
    """Injectable document candidate index."""

    def __init__(self, collection=None, embedder=get_embeddings):
        self._collection = collection
        self.embedder = embedder

    @property
    def collection(self):
        if self._collection is None:
            self._collection = get_document_collection()
        return self._collection

    def retrieve(self, query: str, n_results: int = TOP_K_DOCS):
        return retrieve_document_sources(
            query,
            n_results=n_results,
            target_collection=self.collection,
            embedder=self.embedder,
        )


def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """
    Split text into overlapping chunks for better retrieval.

    Args:
        text: Text to chunk
        chunk_size: Size of each chunk in characters
        overlap: Number of overlapping characters between chunks

    Returns:
        List of text chunks
    """
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]

        if chunk.strip():
            chunks.append(chunk)

        start = end - overlap

        if end >= len(text):
            break

    return chunks


def index_documents(docs_directory, target_collection=None, embedder=get_embeddings):
    """
    Index all documents from the specified directory into ChromaDB.

    Args:
        docs_directory: Path to directory containing documents
    """
    docs_path = Path(docs_directory)

    if not docs_path.exists():
        raise FileNotFoundError(f"Documents directory not found: {docs_directory}")

    documents = []
    metadatas = []
    ids = []
    chunk_counter = 0

    for file_path in docs_path.glob("**/*"):
        if file_path.is_file() and file_path.suffix in [".txt", ".md", ".pdf"]:
            try:
                if file_path.suffix == ".pdf":
                    reader = PdfReader(file_path)
                    content = ""
                    for page in reader.pages:
                        content += page.extract_text() + "\n"
                else:
                    with open(file_path, "r", encoding="utf-8") as f:
                        content = f.read()

                if content.strip():
                    chunks = chunk_text(content)

                    for chunk_idx, chunk in enumerate(chunks):
                        documents.append(chunk)
                        metadatas.append({
                            "source": str(file_path),
                            "filename": file_path.name,
                            "chunk_index": chunk_idx,
                            "total_chunks": len(chunks)
                        })
                        ids.append(f"doc_{chunk_counter}")
                        chunk_counter += 1

                    print(f"Indexed {file_path.name}: {len(chunks)} chunks")
                else:
                    print(f"Skipping empty document: {file_path}")
            except Exception as e:  # noqa: BLE001 - continue indexing other files
                print(f"Error reading {file_path}: {e}")
                continue

    if not documents:
        print("No documents found to index")
        return

    embeddings = embedder(documents)

    target = target_collection or get_document_collection()
    target.add(
        documents=documents,
        embeddings=embeddings.tolist(),
        metadatas=metadatas,
        ids=ids
    )

    print(f"Indexed {len(documents)} chunks from documents into ChromaDB")


def retrieve_documents(query):
    """
    Retrieve top K most relevant documents for a query.
    Always returns exactly TOP_K_DOCS documents.

    Args:
        query: Search query string

    Returns:
        List of document strings
    """
    return [source["content"] for source in retrieve_document_sources(query)]


def retrieve_document_sources(
    query: str,
    n_results: int = TOP_K_DOCS,
    target_collection=None,
    embedder=get_embeddings,
) -> list[RetrievedSource]:
    """Retrieve document chunks with IDs, distance, and provenance metadata."""
    target = target_collection or get_document_collection()
    result_count = min(n_results, target.count())
    if result_count == 0:
        return []

    query_embedding = embedder([query])[0]
    results = target.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=result_count,
        include=["documents", "metadatas", "distances"],
    )

    documents = results.get("documents", [[]])[0]
    ids = results.get("ids", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]
    sources = []
    for source_id, content, metadata, distance in zip(
        ids, documents, metadatas, distances
    ):
        sources.append(
            {
                "citation_id": "",
                "source_type": "document",
                "source_id": source_id,
                "content": content,
                "excerpt": content[:240],
                "score": 0.0,
                "distance": float(distance),
                "filename": metadata.get("filename", metadata.get("source", "document")),
            }
        )
    return sources


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Index documents into ChromaDB")
    parser.add_argument("--docs", type=str, default=DOCS_PATH, help="Path to documents directory")
    args = parser.parse_args()

    index_documents(args.docs)
