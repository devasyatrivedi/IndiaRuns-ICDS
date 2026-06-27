"""Sprint 3 — LLM Ranking Core tests (TDD: tests written before implementation)."""
import pytest


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_pipe_7(monkeypatch):
    """Pipeline that returns 'The candidate scores 7 out of 10.'"""
    def fake_pipe(prompt, max_new_tokens=32, **kw):
        return [{"generated_text": "The candidate scores 7 out of 10."}]
    monkeypatch.setattr("icds.ranking.llm_ranker.pipeline", lambda *a, **kw: fake_pipe)


@pytest.fixture
def mock_pipe_no_digit(monkeypatch):
    """Pipeline that returns text with no digit — should fall back to 5."""
    def fake_pipe(prompt, max_new_tokens=32, **kw):
        return [{"generated_text": "The candidate is a good fit."}]
    monkeypatch.setattr("icds.ranking.llm_ranker.pipeline", lambda *a, **kw: fake_pipe)


@pytest.fixture
def mock_pipe_8_with_noise(monkeypatch):
    """Pipeline returns 'Rating: 8\nSome explanation with the number 42.' — must parse 8."""
    def fake_pipe(prompt, max_new_tokens=32, **kw):
        return [{"generated_text": "Rating: 8\nSome explanation with the number 42."}]
    monkeypatch.setattr("icds.ranking.llm_ranker.pipeline", lambda *a, **kw: fake_pipe)


@pytest.fixture
def mock_pipe_10(monkeypatch):
    """Pipeline returns '10' — boundary value."""
    def fake_pipe(prompt, max_new_tokens=32, **kw):
        return [{"generated_text": "10"}]
    monkeypatch.setattr("icds.ranking.llm_ranker.pipeline", lambda *a, **kw: fake_pipe)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_ranker_returns_int_in_range(mock_pipe_7):
    from icds.ranking.llm_ranker import LLMRanker
    ranker = LLMRanker()
    score = ranker.score_one("Python dev job", "5 years Python, Django")
    assert isinstance(score, int)
    assert 0 <= score <= 10


def test_ranker_returns_7(mock_pipe_7):
    from icds.ranking.llm_ranker import LLMRanker
    ranker = LLMRanker()
    score = ranker.score_one("Python dev job", "5 years Python, Django")
    assert score == 7


def test_ranker_handles_malformed_output(mock_pipe_no_digit):
    from icds.ranking.llm_ranker import LLMRanker
    ranker = LLMRanker()
    score = ranker.score_one("Python dev job", "experienced candidate")
    assert score == 5, f"Expected fallback 5, got {score}"


def test_score_is_parsed_from_first_digit_found(mock_pipe_8_with_noise):
    from icds.ranking.llm_ranker import LLMRanker
    ranker = LLMRanker()
    score = ranker.score_one("ML Engineer", "Deep learning, PyTorch")
    assert score == 8, f"Expected 8, got {score}"


def test_ranker_handles_10(mock_pipe_10):
    from icds.ranking.llm_ranker import LLMRanker
    ranker = LLMRanker()
    score = ranker.score_one("any job", "any profile")
    assert score == 10


def test_batch_returns_same_length(mock_pipe_7):
    from icds.ranking.llm_ranker import LLMRanker
    ranker = LLMRanker()
    profiles = [f"Candidate {i}" for i in range(5)]
    scores = ranker.score_batch("Python dev job", profiles)
    assert len(scores) == 5
    assert all(isinstance(s, int) for s in scores)
    assert all(0 <= s <= 10 for s in scores)
