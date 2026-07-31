"""
Shared fixtures for all tests.
"""

from unittest.mock import Mock

import pytest


@pytest.fixture
def mock_llm_response():
    """
    Mock LLM response for testing.
    """
    mock = Mock()
    mock.choices = [Mock()]
    mock.choices[0].message.content = "Test response"
    return mock


@pytest.fixture
def sample_state():
    """
    Sample state for testing nodes.
    """
    return {
        "question": "What is the meaning of life?",
        "rewritten_query": "What is the philosophical meaning of life?",
        "documents": [
            "The meaning of life is a philosophical question.",
            "Many philosophers have debated the meaning of life.",
            "Life has different meanings to different people."
        ],
        "relevance_score": 4.0,
        "answer": "Life has different meanings to different people according to philosophical perspectives.",
        "is_grounded": True,
        "retry_count": 1,
        "final_answer": ""
    }


@pytest.fixture
def sample_documents():
    """
    Sample documents for testing.
    """
    return [
        "This is a relevant document about the topic.",
        "This document also contains useful information.",
        "Another relevant document with more details."
    ]
