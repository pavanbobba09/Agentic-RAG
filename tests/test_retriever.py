"""
Tests for retriever functions.
"""

from unittest.mock import Mock, patch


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

    mock_collection = Mock()
    mock_collection.count.return_value = 3
    mock_collection.query.return_value = {
        **mock_results,
        "ids": [["1", "2", "3"]],
        "metadatas": [[{}, {}, {}]],
        "distances": [[0.1, 0.2, 0.3]],
    }
    with patch(
        "retriever.vectorstore.get_document_collection",
        return_value=mock_collection,
    ):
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

    mock_collection = Mock()
    mock_collection.count.return_value = 0
    mock_collection.query.return_value = mock_results
    with patch(
        "retriever.vectorstore.get_document_collection",
        return_value=mock_collection,
    ):
        from retriever.vectorstore import retrieve_documents

        result = retrieve_documents("test query")

        assert isinstance(result, list)
        assert len(result) == 0
