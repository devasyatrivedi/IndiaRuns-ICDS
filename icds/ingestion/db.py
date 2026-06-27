"""Sprint 1 — SQLAlchemy ORM models and ingestion helper."""
import json
from datetime import datetime

import pandas as pd
from sqlalchemy import Boolean, Column, DateTime, Float, Integer, String, Text, create_engine
from sqlalchemy.orm import DeclarativeBase, Session


class Base(DeclarativeBase):
    pass


class Candidate(Base):
    __tablename__ = "candidates"

    candidate_id = Column(String, primary_key=True)
    name = Column(String, default="")
    headline = Column(String, default="")
    about = Column(Text, default="")
    location = Column(String, default="")
    country = Column(String, default="")
    years_of_experience = Column(Float, default=0.0)
    current_title = Column(String, default="")
    current_company = Column(String, default="")
    skills_json = Column(Text, default="[]")           # json.dumps(skills_list)
    total_endorsements_from_skills = Column(Integer, default=0)
    # behavioral signals
    profile_completeness_score = Column(Float, default=0.0)
    endorsements_received = Column(Integer, default=0)
    github_activity_score = Column(Float, default=0.0)
    recruiter_response_rate = Column(Float, default=0.0)
    interview_completion_rate = Column(Float, default=0.0)
    offer_acceptance_rate = Column(Float, default=0.0)
    open_to_work_flag = Column(Boolean, default=False)
    connection_count = Column(Integer, default=0)
    shortlisted = Column(Integer, default=0)
    created_at = Column(DateTime, default=datetime.utcnow)


def get_engine(db_url: str = "sqlite:///data/icds.db"):
    return create_engine(db_url)


def ingest_to_db(cleaned_df: pd.DataFrame, session: Session) -> None:
    """Upsert all rows from cleaned_df into the candidates table."""
    for _, row in cleaned_df.iterrows():
        skills = row.get("skills_list", [])
        if not isinstance(skills, list):
            skills = []

        candidate = Candidate(
            candidate_id=str(row.get("candidate_id", "")),
            name=str(row.get("name", "")),
            headline=str(row.get("headline", "")),
            about=str(row.get("about", "")),
            location=str(row.get("location", "")),
            country=str(row.get("country", "")),
            years_of_experience=float(row.get("years_of_experience", 0.0)),
            current_title=str(row.get("current_title", "")),
            current_company=str(row.get("current_company", "")),
            skills_json=json.dumps(skills),
            total_endorsements_from_skills=int(row.get("total_endorsements_from_skills", 0)),
            profile_completeness_score=float(row.get("profile_completeness_score", 0.0)),
            endorsements_received=int(row.get("endorsements_received", 0)),
            github_activity_score=float(row.get("github_activity_score", 0.0)),
            recruiter_response_rate=float(row.get("recruiter_response_rate", 0.0)),
            interview_completion_rate=float(row.get("interview_completion_rate", 0.0)),
            offer_acceptance_rate=float(row.get("offer_acceptance_rate", 0.0)),
            open_to_work_flag=bool(row.get("open_to_work_flag", False)),
            connection_count=int(row.get("connection_count", 0)),
        )
        session.merge(candidate)
    session.commit()
