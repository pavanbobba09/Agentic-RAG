"""
ChromaDB setup for local vector storage.
Handles document indexing and retrieval with chunking.
"""

import chromadb
from pathlib import Path
import os
from pypdf import PdfReader
from retriever.embeddings import get_embeddings
from config import CHROMA_PATH, TOP_K_DOCS, DOCS_PATH, CHUNK_SIZE, CHUNK_OVERLAP


client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = client.get_or_create_collection("documents")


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


def index_documents(docs_directory):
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
            except Exception as e:
                print(f"Error reading {file_path}: {e}")
                continue

    if not documents:
        print("No documents found to index")
        return

    embeddings = get_embeddings(documents)

    collection.add(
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
    query_embedding = get_embeddings([query])[0]

    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=TOP_K_DOCS
    )

    return results["documents"][0] if results["documents"] else []


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Index documents into ChromaDB")
    parser.add_argument("--docs", type=str, default=DOCS_PATH, help="Path to documents directory")
    args = parser.parse_args()

    index_documents(args.docs)
