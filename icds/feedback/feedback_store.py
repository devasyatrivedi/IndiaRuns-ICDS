"""Sprint 6 — Feedback storage and JD hash utility."""
import hashlib
from datetime import datetime

from sqlalchemy import Column, DateTime, Integer, String, create_engine
from sqlalchemy.orm import DeclarativeBase, Session


class FeedbackBase(DeclarativeBase):
    pass


class Feedback(FeedbackBase):
    __tablename__ = "feedback"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(String)
    candidate_id = Column(String)
    jd_hash = Column(String(12))
    feedback = Column(Integer)   # +1 or -1
    created_at = Column(DateTime, default=datetime.utcnow)


def make_jd_hash(jd_text: str) -> str:
    return hashlib.md5(jd_text.encode()).hexdigest()[:12]


class FeedbackStore:
    def __init__(self, session: Session) -> None:
        self._session = session

    def record(
        self,
        session_id: str,
        candidate_id: str,
        jd_hash: str,
        feedback: int,
    ) -> None:
        entry = Feedback(
            session_id=session_id,
            candidate_id=candidate_id,
            jd_hash=jd_hash,
            feedback=feedback,
        )
        self._session.add(entry)
        self._session.commit()

    def negative_candidates_for_jd(self, jd_hash: str) -> set[str]:
        rows = (
            self._session.query(Feedback.candidate_id)
            .filter(Feedback.jd_hash == jd_hash, Feedback.feedback == -1)
            .all()
        )
        return {r.candidate_id for r in rows}

    def counts(self) -> dict:
        total = self._session.query(Feedback).count()
        pos = self._session.query(Feedback).filter(Feedback.feedback == 1).count()
        neg = self._session.query(Feedback).filter(Feedback.feedback == -1).count()
        return {"total": total, "positive": pos, "negative": neg}
