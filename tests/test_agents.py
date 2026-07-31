"""
Tests for agent functions.
Mock the LLM calls to test logic, not LLM output.
"""

from unittest.mock import Mock


def test_query_rewriter_returns_rewritten_query(mocker):
    """
    Test that query rewriter returns a rewritten query string.
    """
    mock_response = Mock()
    mock_response.choices = [Mock()]
    mock_response.choices[0].message.content = "What are the key philosophical perspectives on life meaning?"

    mock_client = Mock()
    mock_client.chat.completions.create.return_value = mock_response

    from agents.query_rewriter import rewrite_query

    result = rewrite_query("What is life about?", client=mock_client)

    assert isinstance(result, str)
    assert len(result) > 0
    assert result == "What are the key philosophical perspectives on life meaning?"


def test_relevance_grader_returns_low_score_for_irrelevant_docs(mocker):
    """
    Test that relevance grader returns low scores for irrelevant documents.
    """
    mock_response = Mock()
    mock_response.choices = [Mock()]
    mock_response.choices[0].message.content = "1"

    mock_client = Mock()
    mock_client.chat.completions.create.return_value = mock_response

    from agents.relevance_grader import grade_document

    result = grade_document(
        "This is completely unrelated text about cooking.",
        "What is machine learning?",
        client=mock_client,
    )

    assert result <= 2


def test_relevance_grader_handles_multiple_documents(mocker):
    """
    Test that grading multiple documents returns an average score.
    """
    call_count = [0]

    def mock_create(*args, **kwargs):
        scores = ["5", "4", "3"]
        response = Mock()
        response.choices = [Mock()]
        response.choices[0].message.content = scores[call_count[0]]
        call_count[0] += 1
        return response

    mock_client = Mock()
    mock_client.chat.completions.create.side_effect = mock_create

    from agents.relevance_grader import grade_documents

    docs = ["doc1", "doc2", "doc3"]
    result = grade_documents(docs, "test question", client=mock_client)

    assert result == 4.0


def test_answer_generator_returns_answer_string(mocker):
    """
    Test that answer generator returns a string answer.
    """
    mock_response = Mock()
    mock_response.choices = [Mock()]
    mock_response.choices[0].message.content = "The documents indicate that X is related to Y."

    mock_client = Mock()
    mock_client.chat.completions.create.return_value = mock_response

    from agents.answer_generator import generate_answer

    result = generate_answer(
        "What is X?",
        ["X is related to Y."],
        client=mock_client,
    )

    assert isinstance(result, str)
    assert len(result) > 0


def test_hallucination_checker_returns_true_for_grounded_answer(mocker):
    """
    Test that hallucination checker returns True for grounded answers.
    """
    mock_response = Mock()
    mock_response.choices = [Mock()]
    mock_response.choices[0].message.content = "YES"

    mock_client = Mock()
    mock_client.chat.completions.create.return_value = mock_response

    from agents.hallucination_checker import check_hallucination

    result = check_hallucination(
        "X is Y",
        ["X is Y according to research."],
        client=mock_client,
    )

    assert result is True


def test_hallucination_checker_returns_false_for_hallucinated_answer(mocker):
    """
    Test that hallucination checker returns False for hallucinated answers.
    """
    mock_response = Mock()
    mock_response.choices = [Mock()]
    mock_response.choices[0].message.content = "NO"

    mock_client = Mock()
    mock_client.chat.completions.create.return_value = mock_response

    from agents.hallucination_checker import check_hallucination

    result = check_hallucination(
        "X is Z",
        ["X is Y"],
        client=mock_client,
    )

    assert result is False
