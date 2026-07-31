"""
HuggingFace embedding model setup.
Free embeddings that run on CPU with good quality.
"""

from functools import lru_cache

from sentence_transformers import SentenceTransformer

from config import EMBEDDING_MODEL


@lru_cache(maxsize=4)
def get_embedding_model(model_name=EMBEDDING_MODEL):
    """Load an embedding model only when embeddings are first requested."""
    return SentenceTransformer(model_name)


def get_embeddings(texts, model=None):
    """
    Generate embeddings for a list of texts.

    Args:
        texts: List of strings to embed

    Returns:
        List of embedding vectors
    """
    encoder = model or get_embedding_model()
    return encoder.encode(texts, convert_to_numpy=True)
