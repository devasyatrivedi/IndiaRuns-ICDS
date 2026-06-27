"""Sprint 5 & 6 — FastAPI route handlers."""
import json
import logging
from pathlib import Path

from fastapi import APIRouter, Depends, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from icds.api.deps import get_db_engine
from icds.ingestion.db import Candidate

logger = logging.getLogger(__name__)

TEMPLATES_DIR = Path(__file__).parent.parent / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

router = APIRouter()


# ---------------------------------------------------------------------------
# Full pipeline helper (top-level function so tests can monkeypatch it)
# ---------------------------------------------------------------------------

def run_search_pipeline(jd_text: str) -> list[dict]:
    """Embed JD → FAISS top-50 → LLM rank → hybrid score → top-10."""
    from icds.api.deps import get_db_engine as _get_engine
    from icds.embeddings.faiss_store import FAISSStore
    from icds.ranking.llm_ranker import LLMRanker
    from icds.scoring.hybrid_scorer import HybridScorer

    engine = _get_engine()
    faiss_index = Path("data/faiss.index")
    if not faiss_index.exists():
        return []

    store = FAISSStore()
    store.load()
    faiss_results = store.query(jd_text, k=50)
    if not faiss_results:
        return []

    cand_ids = [r["candidate_id"] for r in faiss_results]
    cosine_map = {r["candidate_id"]: r["score"] for r in faiss_results}

    with Session(engine) as session:
        db_candidates = session.query(Candidate).filter(
            Candidate.candidate_id.in_(cand_ids)
        ).all()

    if not db_candidates:
        return []

    ranker = LLMRanker()
    profile_texts = [
        f"{c.name} | {c.current_title} | Skills: {', '.join(json.loads(c.skills_json or '[]'))} | {c.about[:300]}"
        for c in db_candidates
    ]
    llm_scores = ranker.score_batch(jd_text, profile_texts)

    candidates_for_scorer = []
    for cand, llm_score in zip(db_candidates, llm_scores):
        signal_score = (
            cand.endorsements_received
            + cand.profile_completeness_score / 10
            + cand.github_activity_score / 10
        )
        candidates_for_scorer.append({
            "candidate_id": cand.candidate_id,
            "name": cand.name,
            "current_title": cand.current_title,
            "cosine_score": cosine_map.get(cand.candidate_id, 0.0),
            "llm_score": llm_score,
            "signal_score": signal_score,
        })

    return HybridScorer().rank(candidates_for_scorer, top_n=10)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@router.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(request, "index.html")


@router.post("/search", response_class=HTMLResponse)
async def search(
    request: Request,
    jd_text: str = Form(...),
    engine: Engine = Depends(get_db_engine),
):
    if not jd_text or not jd_text.strip():
        raise HTTPException(status_code=400, detail="Please enter a job description.")

    results = run_search_pipeline(jd_text.strip())
    return templates.TemplateResponse(
        request,
        "results.html",
        {"results": results, "jd_text": jd_text.strip()},
    )


@router.post("/shortlist/{candidate_id}")
async def shortlist_candidate(
    candidate_id: str,
    engine: Engine = Depends(get_db_engine),
):
    with Session(engine) as session:
        cand = session.get(Candidate, candidate_id)
        if cand is None:
            raise HTTPException(status_code=404, detail=f"Candidate {candidate_id} not found.")
        cand.shortlisted = 1
        session.commit()
    return RedirectResponse(url="/shortlist", status_code=302)


@router.get("/shortlist", response_class=HTMLResponse)
async def shortlist_page(
    request: Request,
    engine: Engine = Depends(get_db_engine),
):
    with Session(engine) as session:
        shortlisted = session.query(Candidate).filter(Candidate.shortlisted == 1).all()
    return templates.TemplateResponse(
        request,
        "shortlist.html",
        {"candidates": shortlisted},
    )


# ---------------------------------------------------------------------------
# Sprint 6 — Feedback routes
# ---------------------------------------------------------------------------

@router.post("/feedback/{candidate_id}")
async def record_feedback(
    candidate_id: str,
    jd_hash: str = Form(...),
    value: int = Form(...),          # +1 or -1
    session_id: str = Form(default="default"),
    engine: Engine = Depends(get_db_engine),
):
    from icds.feedback.feedback_store import FeedbackBase, FeedbackStore
    with Session(engine) as session:
        FeedbackBase.metadata.create_all(engine)
        store = FeedbackStore(session)
        store.record(
            session_id=session_id,
            candidate_id=candidate_id,
            jd_hash=jd_hash,
            feedback=value,
        )
    return {"status": "recorded"}


@router.get("/metrics")
async def metrics(engine: Engine = Depends(get_db_engine)):
    from icds.feedback.feedback_store import Feedback, FeedbackBase
    from icds.ingestion.db import Candidate

    with Session(engine) as session:
        FeedbackBase.metadata.create_all(engine)
        total_searches = session.query(Candidate).count()
        shortlisted = session.query(Candidate).filter(Candidate.shortlisted == 1).count()
        shortlist_rate = round(shortlisted / total_searches, 4) if total_searches else 0.0

        pos = session.query(Feedback).filter(Feedback.feedback == 1).count()
        neg = session.query(Feedback).filter(Feedback.feedback == -1).count()

    return {
        "total_searches": total_searches,
        "shortlist_rate": shortlist_rate,
        "positive_feedback": pos,
        "negative_feedback": neg,
    }
