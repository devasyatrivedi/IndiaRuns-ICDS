"""Sprint 1 — Data Foundation.
Tests written BEFORE implementation (TDD). Each test must fail on first run,
then pass once the implementation is in place.
"""
import json
import os
import pytest
import pandas as pd
from pathlib import Path
from pydantic import ValidationError
from sqlalchemy import create_engine
from sqlalchemy.orm import Session


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
BUNDLE_ROOT = (
    Path(__file__).parent.parent
    / "data/raw/bundle"
    / "[PUB] India_runs_data_and_ai_challenge"
    / "India_runs_data_and_ai_challenge"
)
JSONL_PATH = BUNDLE_ROOT / "candidates.jsonl"


def _load_sample_records(n: int = 20) -> list[dict]:
    records = []
    with open(JSONL_PATH, encoding="utf-8") as f:
        for line in f:
            if len(records) >= n:
                break
            records.append(json.loads(line))
    return records


# ---------------------------------------------------------------------------
# Sprint 1 — test_csv_downloads_to_expected_path  (download already done)
# ---------------------------------------------------------------------------
def test_jsonl_exists_and_nonempty():
    """Downloader already ran; verify the JSONL bundle is present and non-empty."""
    assert JSONL_PATH.exists(), f"candidates.jsonl not found at {JSONL_PATH}"
    assert JSONL_PATH.stat().st_size > 1_000_000, "candidates.jsonl seems too small"


# ---------------------------------------------------------------------------
# Sprint 1 — test_schema_inspector_prints_all_columns
# ---------------------------------------------------------------------------
def test_schema_inspector_returns_required_keys():
    from icds.ingestion.cleaner import inspect_schema
    report = inspect_schema(JSONL_PATH, sample_size=5)
    assert "top_level_keys" in report
    assert "candidate_id" in report["top_level_keys"]
    assert "profile_fields" in report
    assert "redrob_signal_fields" in report
    assert "sample_records" in report
    assert len(report["sample_records"]) == 5


# ---------------------------------------------------------------------------
# Sprint 1 — test_cleaning_is_idempotent
# ---------------------------------------------------------------------------
def test_cleaning_is_idempotent():
    from icds.ingestion.cleaner import clean, records_to_df
    records = _load_sample_records(10)
    df1 = clean(records_to_df(records))
    df2 = clean(df1.copy())
    # Compare text columns for idempotency
    text_cols = [c for c in df1.columns if df1[c].dtype == object]
    for col in text_cols:
        assert df1[col].tolist() == df2[col].tolist(), f"Column {col!r} not idempotent"


# ---------------------------------------------------------------------------
# Sprint 1 — test_pydantic_model_rejects_missing_required_field
# ---------------------------------------------------------------------------
def test_pydantic_model_rejects_missing_required_field():
    from icds.ingestion.models import CandidateProfile
    with pytest.raises(ValidationError):
        CandidateProfile()  # candidate_id is required


# ---------------------------------------------------------------------------
# Sprint 1 — test_pydantic_model_accepts_valid_row
# ---------------------------------------------------------------------------
def test_pydantic_model_accepts_valid_row():
    from icds.ingestion.cleaner import records_to_df, clean
    from icds.ingestion.models import CandidateProfile

    records = _load_sample_records(1)
    df = clean(records_to_df(records))
    row = df.iloc[0].to_dict()
    profile = CandidateProfile(**row)
    assert profile.candidate_id.startswith("CAND_")
    assert isinstance(profile.years_of_experience, float)
    assert isinstance(profile.skills_list, list)


# ---------------------------------------------------------------------------
# Sprint 1 — test_db_ingest_row_count_matches_cleaned_df
# ---------------------------------------------------------------------------
def test_db_ingest_row_count_matches_cleaned_df(tmp_path):
    from icds.ingestion.cleaner import records_to_df, clean
    from icds.ingestion.db import Base, Candidate, ingest_to_db

    engine = create_engine(f"sqlite:///{tmp_path}/test.db")
    Base.metadata.create_all(engine)

    records = _load_sample_records(15)
    df = clean(records_to_df(records))

    with Session(engine) as session:
        ingest_to_db(df, session)
        count = session.query(Candidate).count()

    assert count == len(df), f"Expected {len(df)} rows, got {count}"
