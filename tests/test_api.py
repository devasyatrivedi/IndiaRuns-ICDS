"""Sprint 5 — FastAPI API + Dashboard tests."""
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def db_engine(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("db")
    engine = create_engine(f"sqlite:///{tmp}/test.db")
    from icds.ingestion.db import Base
    Base.metadata.create_all(engine)
    return engine


@pytest.fixture(scope="module")
def client(db_engine):
    from icds.api.main import app
    from icds.api.deps import get_db_engine
    app.dependency_overrides[get_db_engine] = lambda: db_engine
    from fastapi.testclient import TestClient
    with TestClient(app, raise_server_exceptions=True) as c:
        yield c
    app.dependency_overrides.clear()


@pytest.fixture
def fake_pipeline_results():
    return [
        {
            "candidate_id": f"CAND_000000{i}",
            "name": f"Candidate {i}",
            "current_title": "Engineer",
            "hybrid_score": float(90 - i * 5),
            "explanation_line": f"Semantic: 90% | LLM fit: {9 - i}/10 | Signals: 80%",
        }
        for i in range(2)
    ]


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_home_page_returns_200(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert "<textarea" in resp.text


def test_search_returns_results(client, monkeypatch, fake_pipeline_results):
    import icds.api.routes as routes
    monkeypatch.setattr(routes, "run_search_pipeline", lambda jd_text: fake_pipeline_results)
    resp = client.post("/search", data={"jd_text": "Python developer"})
    assert resp.status_code == 200
    assert "Candidate 0" in resp.text or "Rank" in resp.text


def test_search_empty_jd_returns_400(client):
    resp = client.post("/search", data={"jd_text": "   "})
    assert resp.status_code == 400


def test_shortlist_marks_candidate_in_db(client, db_engine):
    from icds.ingestion.db import Candidate
    with Session(db_engine) as session:
        existing = session.get(Candidate, "CAND_0000001")
        if existing is None:
            session.add(Candidate(candidate_id="CAND_0000001", name="Test Candidate"))
            session.commit()

    resp = client.post("/shortlist/CAND_0000001", follow_redirects=False)
    assert resp.status_code in (200, 302)

    with Session(db_engine) as session:
        cand = session.get(Candidate, "CAND_0000001")
        assert cand is not None
        assert cand.shortlisted == 1


def test_shortlist_page_returns_200(client):
    resp = client.get("/shortlist")
    assert resp.status_code == 200
