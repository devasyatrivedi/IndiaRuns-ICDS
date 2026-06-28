"""Sprint D / E — End-to-end ranking pipeline tests."""
import csv
import json
import sys
import time
from pathlib import Path

import pytest

BUNDLE_ROOT = (
    Path(__file__).parent.parent
    / "data/raw/bundle"
    / "[PUB] India_runs_data_and_ai_challenge"
    / "India_runs_data_and_ai_challenge"
)


@pytest.fixture
def sample_candidates() -> list[dict]:
    with open(BUNDLE_ROOT / "sample_candidates.json", encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture
def jd_text() -> str:
    from docx import Document

    doc = Document(BUNDLE_ROOT / "job_description.docx")
    return "\n".join([p.text for p in doc.paragraphs if p.text.strip()])


@pytest.fixture
def mock_llm_ranker(monkeypatch):
    """Mock LLMRanker to always return 7 (fast, deterministic)."""

    class FakeRanker:
        def score_one(self, jd: str, profile_text: str) -> int:
            return 7

        def score_batch(self, jd: str, profile_texts: list[str]) -> list[int]:
            return [7] * len(profile_texts)

    monkeypatch.setattr("icds.ranking.llm_ranker.LLMRanker", FakeRanker)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_csv_rows(path: Path) -> list[list[str]]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.reader(f))


def _make_honeypot(candidate_id: str) -> dict:
    """Create an impossible candidate profile."""
    return {
        "candidate_id": candidate_id,
        "profile": {
            "anonymized_name": "Honeypot",
            "headline": "AI God",
            "summary": "I know everything.",
            "location": "Nowhere",
            "country": "Nowhere",
            "years_of_experience": 99.0,
            "current_title": "Supreme AI Engineer",
            "current_company": "FakeCo",
            "current_company_size": "1",
            "current_industry": "AI",
        },
        "career_history": [],
        "education": [],
        "skills": [],
        "certifications": [],
        "languages": [],
        "redrob_signals": {
            "profile_completeness_score": 100.0,
            "signup_date": "2025-01-01",
            "last_active_date": "2026-01-01",
            "open_to_work_flag": True,
            "profile_views_received_30d": 0,
            "applications_submitted_30d": 0,
            "recruiter_response_rate": 0.0,
            "avg_response_time_hours": 0.0,
            "skill_assessment_scores": {},
            "connection_count": 0,
            "endorsements_received": 0,
            "notice_period_days": 0,
            "expected_salary_range_inr_lpa": {"min": 0, "max": 0},
            "preferred_work_mode": "remote",
            "willing_to_relocate": False,
            "github_activity_score": 0.0,
            "search_appearance_30d": 0,
            "saved_by_recruiters_30d": 0,
            "interview_completion_rate": 0.0,
            "offer_acceptance_rate": 0.0,
            "verified_email": False,
            "verified_phone": False,
            "linkedin_connected": False,
        },
    }


def _duplicate_candidates(base: list[dict], n: int) -> list[dict]:
    """Duplicate candidates to reach at least n total, perturbing IDs."""
    result = []
    seen_ids = {c["candidate_id"] for c in base}
    counter = 1
    while len(result) < n:
        for c in base:
            if len(result) >= n:
                break
            new_c = json.loads(json.dumps(c))
            # Generate a unique CAND_XXXXXXX id
            while True:
                cand_id = f"CAND_{counter:07d}"
                counter += 1
                if cand_id not in seen_ids:
                    seen_ids.add(cand_id)
                    break
            new_c["candidate_id"] = cand_id
            result.append(new_c)
    return result


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_rank_py_cli_produces_csv(tmp_path, monkeypatch, sample_candidates, jd_text):
    """Run rank.py --sample and verify a 4-column CSV is produced."""
    import rank

    output = tmp_path / "ranked_candidates.csv"

    monkeypatch.setattr(sys, "argv", ["rank.py", "--sample", "--out", str(output)])
    monkeypatch.setattr(rank, "load_jd", lambda p: jd_text)

    rank.main()

    assert output.exists()
    rows = _load_csv_rows(output)
    assert rows[0] == ["candidate_id", "rank", "score", "reasoning"]
    # Sample has 50 candidates → at most 50 data rows
    assert len(rows) <= 51
    for row in rows[1:]:
        assert len(row) == 4
        assert row[0].startswith("CAND_")
        assert row[1].isdigit()
        float(row[2])  # score must be a float


def test_output_passes_validator(tmp_path, monkeypatch, sample_candidates, jd_text, mock_llm_ranker):
    """Generate 100 synthetic candidates, run pipeline, and assert validator passes."""
    import importlib.util
    import rank

    # Load validator as a standalone module
    validator_path = (
        BUNDLE_ROOT / "validate_submission.py"
    )
    spec = importlib.util.spec_from_file_location("validate_submission", validator_path)
    validator_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(validator_mod)

    candidates = _duplicate_candidates(sample_candidates, 100)
    output = tmp_path / "team_test.csv"

    monkeypatch.setattr(rank, "load_candidates", lambda p: candidates)
    monkeypatch.setattr(rank, "load_jd", lambda p: jd_text)

    ranked = rank.run_pipeline(candidates, jd_text, use_cache=False)
    from icds.output.submission_writer import write_submission
    write_submission(ranked, output)

    errors = validator_mod.validate_submission(output)
    assert not errors, f"Validator errors: {errors}"


def test_pipeline_under_time_limit(tmp_path, monkeypatch, sample_candidates, jd_text, mock_llm_ranker):
    """Mock LLM and assert the sample pipeline finishes in < 10 seconds."""
    import rank

    start = time.perf_counter()
    ranked = rank.run_pipeline(sample_candidates, jd_text, use_cache=False)
    elapsed = time.perf_counter() - start

    assert elapsed < 10, f"Pipeline took {elapsed:.2f}s, expected < 10s"
    assert len(ranked) > 0


def test_honeypots_excluded_from_top_100(tmp_path, monkeypatch, sample_candidates, jd_text, mock_llm_ranker):
    """Inject a honeypot candidate and ensure it never appears in the top 100."""
    import rank

    candidates = _duplicate_candidates(sample_candidates, 100)
    honeypot = _make_honeypot("CAND_HONEYPOT")
    candidates.append(honeypot)

    ranked = rank.run_pipeline(candidates, jd_text, use_cache=False)
    top_ids = {c["candidate_id"] for c in ranked[:100]}
    assert "CAND_HONEYPOT" not in top_ids, "Honeypot candidate appeared in top 100"


def test_metadata_yaml_has_required_keys():
    """Verify submission_metadata.yaml contains the required top-level keys."""
    import yaml

    path = Path("submission_metadata.yaml")
    assert path.exists(), f"{path} not found"
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)

    required = [
        "team_name",
        "primary_contact",
        "github_repo",
        "sandbox_link",
        "reproduce_command",
        "compute",
        "declarations",
    ]
    for key in required:
        assert key in data, f"Missing required key: {key}"
