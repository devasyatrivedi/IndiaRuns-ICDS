"""Sprint 1 — Pydantic v2 data models."""
from pydantic import BaseModel, model_validator


class CandidateProfile(BaseModel):
    candidate_id: str
    name: str = ""
    headline: str = ""
    about: str = ""
    location: str = ""
    country: str = ""
    years_of_experience: float = 0.0
    current_title: str = ""
    current_company: str = ""
    skills_list: list[str] = []
    total_endorsements_from_skills: int = 0
    # behavioral signals
    profile_completeness_score: float = 0.0
    endorsements_received: int = 0
    github_activity_score: float = 0.0
    recruiter_response_rate: float = 0.0
    interview_completion_rate: float = 0.0
    offer_acceptance_rate: float = 0.0
    open_to_work_flag: bool = False
    connection_count: int = 0

    @model_validator(mode="before")
    @classmethod
    def coerce_skills(cls, v: dict) -> dict:
        """Ensure skills_list is always a list, never a bare string."""
        raw = v.get("skills_list")
        if isinstance(raw, str):
            import re
            v["skills_list"] = [s.strip() for s in re.split(r"[,;|]", raw) if s.strip()]
        elif raw is None:
            v["skills_list"] = []
        return v
