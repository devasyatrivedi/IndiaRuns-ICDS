"""Sprint 4 — Hybrid Scorer tests (TDD: written before implementation)."""
import pytest


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_scored_candidates() -> list[dict]:
    """10 candidates with varying cosine, llm, and signal scores."""
    return [
        {"candidate_id": f"CAND_000000{i}", "name": f"Candidate {i}",
         "cosine_score": round(0.5 + i * 0.04, 2),
         "llm_score": i % 11,
         "signal_score": float(i * 10)}
        for i in range(10)
    ]


@pytest.fixture
def zero_signal_candidates() -> list[dict]:
    return [
        {"candidate_id": "CAND_0000001", "name": "A",
         "cosine_score": 0.9, "llm_score": 8, "signal_score": 0.0},
        {"candidate_id": "CAND_0000002", "name": "B",
         "cosine_score": 0.5, "llm_score": 5, "signal_score": 0.0},
    ]


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_all_scores_in_range(sample_scored_candidates):
    from icds.scoring.hybrid_scorer import HybridScorer
    scorer = HybridScorer()
    results = scorer.rank(sample_scored_candidates, top_n=5)
    assert all(0 <= r["hybrid_score"] <= 100 for r in results), \
        f"Out-of-range scores: {[r['hybrid_score'] for r in results]}"


def test_ranking_is_monotone_descending(sample_scored_candidates):
    from icds.scoring.hybrid_scorer import HybridScorer
    scorer = HybridScorer()
    results = scorer.rank(sample_scored_candidates, top_n=5)
    scores = [r["hybrid_score"] for r in results]
    assert scores == sorted(scores, reverse=True), f"Not sorted: {scores}"


def test_top_n_respected(sample_scored_candidates):
    from icds.scoring.hybrid_scorer import HybridScorer
    scorer = HybridScorer()
    results = scorer.rank(sample_scored_candidates, top_n=3)
    assert len(results) == 3


def test_explanation_line_present(sample_scored_candidates):
    from icds.scoring.hybrid_scorer import HybridScorer
    scorer = HybridScorer()
    results = scorer.rank(sample_scored_candidates, top_n=1)
    line = results[0]["explanation_line"]
    assert "Semantic" in line
    assert "LLM fit" in line
    assert "Signals" in line


def test_normalisation_handles_zero_division(zero_signal_candidates):
    from icds.scoring.hybrid_scorer import HybridScorer
    scorer = HybridScorer()
    results = scorer.rank(zero_signal_candidates, top_n=1)
    assert results[0]["hybrid_score"] >= 0


def test_returns_all_when_top_n_exceeds_input(sample_scored_candidates):
    from icds.scoring.hybrid_scorer import HybridScorer
    scorer = HybridScorer()
    results = scorer.rank(sample_scored_candidates, top_n=100)
    assert len(results) == len(sample_scored_candidates)


def test_weights_sum_to_one():
    from icds.scoring.hybrid_scorer import HybridScorer
    w = HybridScorer.WEIGHTS
    assert abs(sum(w.values()) - 1.0) < 1e-9, f"Weights do not sum to 1: {w}"
