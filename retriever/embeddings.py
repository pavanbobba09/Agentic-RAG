"""
HuggingFace embedding model setup.
Free embeddings that run on CPU with good quality.
"""

from sentence_transformers import SentenceTransformer
from config import EMBEDDING_MODEL

embedding_model = SentenceTransformer(EMBEDDING_MODEL)


def get_embeddings(texts):
    """
    Generate embeddings for a list of texts.

    Args:
        texts: List of strings to embed

    Returns:
        List of embedding vectors
    """
    return embedding_model.encode(texts, convert_to_numpy=True)
