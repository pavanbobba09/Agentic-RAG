"""
Tests for retriever functions.
"""

import pytest
from unittest.mock import patch, Mock


def test_get_embeddings_returns_numpy_array():
    """
    Test that get_embeddings returns a numpy array.
    """
    from retriever.embeddings import get_embeddings

    result = get_embeddings(["test text"])

    assert result is not None
    assert len(result) > 0


def test_retrieve_documents_returns_list_of_strings():
    """
    Test that retrieve documents returns a list of strings.
    """
    mock_results = {
        "documents": [["doc1", "doc2", "doc3"]]
    }

    with patch("retriever.vectorstore.collection.query", return_value=mock_results):
        from retriever.vectorstore import retrieve_documents

        result = retrieve_documents("test query")

        assert isinstance(result, list)
        assert len(result) == 3


def test_retrieve_documents_returns_empty_list_when_no_results():
    """
    Test that retrieve documents returns empty list when no results found.
    """
    mock_results = {
        "documents": [[]]
    }

    with patch("retriever.vectorstore.collection.query", return_value=mock_results):
        from retriever.vectorstore import retrieve_documents

        result = retrieve_documents("test query")

        assert isinstance(result, list)
        assert len(result) == 0
