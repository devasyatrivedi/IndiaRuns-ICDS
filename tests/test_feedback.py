"""Sprint 6 — Feedback Loop tests (TDD: written before implementation)."""
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def db_engine(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path}/test.db")
    from icds.ingestion.db import Base
    from icds.feedback.feedback_store import FeedbackBase
    Base.metadata.create_all(engine)
    FeedbackBase.metadata.create_all(engine)
    return engine


@pytest.fixture
def session(db_engine):
    with Session(db_engine) as s:
        yield s


@pytest.fixture(scope="module")
def api_client(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("db")
    engine = create_engine(f"sqlite:///{tmp}/test.db")
    from icds.ingestion.db import Base
    from icds.feedback.feedback_store import FeedbackBase
    Base.metadata.create_all(engine)
    FeedbackBase.metadata.create_all(engine)

    from icds.api.main import app
    from icds.api.deps import get_db_engine
    app.dependency_overrides[get_db_engine] = lambda: engine
    from fastapi.testclient import TestClient
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


# ---------------------------------------------------------------------------
# FeedbackStore tests
# ---------------------------------------------------------------------------

def test_feedback_is_stored(session):
    from icds.feedback.feedback_store import FeedbackStore, Feedback
    store = FeedbackStore(session)
    store.record(session_id="s1", candidate_id="c1", jd_hash="abc123", feedback=1)
    assert session.query(Feedback).count() == 1


def test_positive_and_negative_stored(session):
    from icds.feedback.feedback_store import FeedbackStore, Feedback
    store = FeedbackStore(session)
    store.record(session_id="s1", candidate_id="c1", jd_hash="abc123", feedback=1)
    store.record(session_id="s1", candidate_id="c2", jd_hash="abc123", feedback=-1)
    assert session.query(Feedback).count() == 2


def test_jd_hash_utility():
    from icds.feedback.feedback_store import make_jd_hash
    h = make_jd_hash("Python developer with 5 years experience")
    assert len(h) == 12
    assert h == make_jd_hash("Python developer with 5 years experience")


# ---------------------------------------------------------------------------
# Reranker tests
# ---------------------------------------------------------------------------

def test_negative_feedback_applies_penalty():
    from icds.feedback.reranker import Reranker
    reranker = Reranker()
    candidates = [
        {"candidate_id": "c1", "hybrid_score": 80.0},
        {"candidate_id": "c2", "hybrid_score": 75.0},
    ]
    result = reranker.apply(candidates, neg_history={"c1"})
    assert result[0]["candidate_id"] == "c2", "c2 should rank higher after c1 penalty"


def test_penalty_multiplier_is_0_85():
    from icds.feedback.reranker import Reranker
    result = Reranker().apply(
        [{"candidate_id": "c1", "hybrid_score": 100.0}],
        neg_history={"c1"},
    )
    assert abs(result[0]["hybrid_score"] - 85.0) < 0.01


def test_no_penalty_without_negative_history():
    from icds.feedback.reranker import Reranker
    candidates = [{"candidate_id": "c1", "hybrid_score": 90.0}]
    result = Reranker().apply(candidates, neg_history=set())
    assert result[0]["hybrid_score"] == 90.0


# ---------------------------------------------------------------------------
# Metrics endpoint test
# ---------------------------------------------------------------------------

def test_metrics_endpoint_returns_json(api_client):
    resp = api_client.get("/metrics")
    assert resp.status_code == 200
    data = resp.json()
    assert "total_searches" in data
    assert "shortlist_rate" in data
    assert "positive_feedback" in data
    assert "negative_feedback" in data
