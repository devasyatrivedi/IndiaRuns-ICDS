"""Sprint 3 — Prompt templates (constants only)."""

RANKER_PROMPT = (
    "You are an expert recruiter. Given the job description and the candidate "
    "profile below, rate the candidate's fit on a scale of 0 to 10. "
    "Think step by step.\n\n"
    "Job Description:\n{jd}\n\n"
    "Candidate Profile:\n{profile}\n\n"
    "Rating (0-10):"
)
