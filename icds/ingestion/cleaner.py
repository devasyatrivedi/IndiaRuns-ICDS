"""Sprint 1 — Data cleaner for JSONL candidate records."""
import json
import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

# Maps semantic names → column names in the flattened DataFrame.
# Update this dict if the dataset schema changes — it is the single source of truth.
COLUMN_MAP: dict[str, str] = {
    "candidate_id": "candidate_id",
    "name": "name",
    "headline": "headline",
    "about": "about",
    "location": "location",
    "country": "country",
    "years_of_experience": "years_of_experience",
    "current_title": "current_title",
    "current_company": "current_company",
    "skills": "skills_list",
    # behavioral signals
    "profile_completeness": "profile_completeness_score",
    "endorsements": "endorsements_received",
    "github_score": "github_activity_score",
    "response_rate": "recruiter_response_rate",
    "interview_rate": "interview_completion_rate",
    "offer_rate": "offer_acceptance_rate",
}


def inspect_schema(path: Path, sample_size: int = 5) -> dict:
    """Read JSONL and return a schema report dict."""
    path = Path(path)
    records: list[dict] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
            if len(records) >= sample_size:
                break

    if not records:
        return {"top_level_keys": [], "profile_fields": [], "redrob_signal_fields": [], "sample_records": []}

    top_level_keys = list(records[0].keys())
    profile_fields = list(records[0].get("profile", {}).keys())
    redrob_signal_fields = list(records[0].get("redrob_signals", {}).keys())

    report = {
        "top_level_keys": top_level_keys,
        "profile_fields": profile_fields,
        "redrob_signal_fields": redrob_signal_fields,
        "sample_records": records,
    }

    logger.info("Top-level keys: %s", top_level_keys)
    logger.info("Profile fields: %s", profile_fields)
    logger.info("Redrob signal fields: %s", redrob_signal_fields)
    return report


def records_to_df(records: list[dict]) -> pd.DataFrame:
    """Flatten nested JSONL records into a flat DataFrame."""
    rows = []
    for rec in records:
        profile = rec.get("profile", {})
        signals = rec.get("redrob_signals", {})
        skills_raw = rec.get("skills", [])

        skills_list = [s["name"] for s in skills_raw if isinstance(s, dict) and "name" in s]
        total_endorsements = sum(
            s.get("endorsements", 0) for s in skills_raw if isinstance(s, dict)
        )

        row = {
            "candidate_id": rec.get("candidate_id", ""),
            "name": profile.get("anonymized_name", ""),
            "headline": profile.get("headline", ""),
            "about": profile.get("summary", ""),
            "location": profile.get("location", ""),
            "country": profile.get("country", ""),
            "years_of_experience": float(profile.get("years_of_experience", 0.0) or 0.0),
            "current_title": profile.get("current_title", ""),
            "current_company": profile.get("current_company", ""),
            "skills_list": skills_list,
            "total_endorsements_from_skills": total_endorsements,
            # redrob behavioral signals
            "profile_completeness_score": float(signals.get("profile_completeness_score", 0.0) or 0.0),
            "endorsements_received": int(signals.get("endorsements_received", 0) or 0),
            "github_activity_score": float(signals.get("github_activity_score", 0.0) or 0.0),
            "recruiter_response_rate": float(signals.get("recruiter_response_rate", 0.0) or 0.0),
            "interview_completion_rate": float(signals.get("interview_completion_rate", 0.0) or 0.0),
            "offer_acceptance_rate": float(signals.get("offer_acceptance_rate", 0.0) or 0.0),
            "open_to_work_flag": bool(signals.get("open_to_work_flag", False)),
            "connection_count": int(signals.get("connection_count", 0) or 0),
        }
        rows.append(row)
    return pd.DataFrame(rows)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize and clean the flat DataFrame. Idempotent."""
    df = df.copy()

    # Strip whitespace from all string columns
    str_cols = [c for c in df.columns if df[c].dtype == object and c != "skills_list"]
    for col in str_cols:
        df[col] = df[col].fillna("").astype(str).str.strip()

    # Lowercase text fields
    for col in ("current_title", "headline", "about", "location", "country", "current_company"):
        if col in df.columns:
            df[col] = df[col].str.lower()

    # Ensure skills_list is always a list of stripped lowercase strings
    def _normalise_skills(val) -> list[str]:
        if isinstance(val, list):
            return [str(s).strip().lower() for s in val if s]
        if isinstance(val, str) and val:
            import re
            return [s.strip().lower() for s in re.split(r"[,;|]", val) if s.strip()]
        return []

    if "skills_list" in df.columns:
        df["skills_list"] = df["skills_list"].apply(_normalise_skills)

    # Fill numeric nulls with 0.0
    num_cols = df.select_dtypes(include="number").columns
    df[num_cols] = df[num_cols].fillna(0.0)

    # Clamp github_activity_score: -1 means "no GitHub" — treat as 0 for scoring
    if "github_activity_score" in df.columns:
        df["github_activity_score"] = df["github_activity_score"].clip(lower=0.0)

    # Clamp offer_acceptance_rate: -1 means "no offer history" — treat as 0
    if "offer_acceptance_rate" in df.columns:
        df["offer_acceptance_rate"] = df["offer_acceptance_rate"].clip(lower=0.0)

    return df
