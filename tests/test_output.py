"""Sprint 7 — Output exporter tests (TDD: written before implementation)."""
import csv

import pytest


# ---------------------------------------------------------------------------
# Fixtures / factory
# ---------------------------------------------------------------------------

def make_candidate(**overrides) -> dict:
    """A fully-populated ranked-candidate dict as produced by HybridScorer.rank()."""
    base = {
        "candidate_id": "CAND_0000001",
        "name": "Ada Lovelace",
        "current_title": "data scientist",
        "years_of_experience": 8.0,
        "skills_list": ["python", "ml", "sql", "nlp", "pytorch", "docker", "aws"],
        "cosine_score": 0.87,
        "llm_score": 8,
        "signal_score": 0.72,
        "hybrid_score": 84.3,
        "explanation_line": "Semantic: 87% | LLM fit: 8/10 | Signals: 72%",
    }
    base.update(overrides)
    return base


def read_csv_rows(path) -> list[list[str]]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.reader(f))


# ---------------------------------------------------------------------------
# _tier — all four boundary values
# ---------------------------------------------------------------------------

def test_tier_boundary_highly_recommended():
    from icds.output.exporter import _tier
    assert _tier(80.0) == "Highly Recommended"


def test_tier_boundary_recommended():
    from icds.output.exporter import _tier
    assert _tier(60.0) == "Recommended"


def test_tier_boundary_consider():
    from icds.output.exporter import _tier
    assert _tier(40.0) == "Consider"


def test_tier_boundary_not_recommended():
    from icds.output.exporter import _tier
    assert _tier(39.9) == "Not Recommended"


def test_tier_just_below_each_threshold():
    from icds.output.exporter import _tier
    assert _tier(79.9) == "Recommended"
    assert _tier(59.9) == "Consider"
    assert _tier(0.0) == "Not Recommended"
    assert _tier(100.0) == "Highly Recommended"


# ---------------------------------------------------------------------------
# _build_row — 12 columns, skill cap
# ---------------------------------------------------------------------------

def test_build_row_has_all_twelve_columns_in_order():
    from icds.output.exporter import _build_row, CANONICAL_HEADERS
    row = _build_row(make_candidate(), rank=1)
    assert list(row.keys()) == CANONICAL_HEADERS
    assert len(row) == 12


def test_build_row_caps_skills_at_five():
    from icds.output.exporter import _build_row
    row = _build_row(make_candidate(), rank=1)  # candidate has 7 skills
    skills = [s for s in row["key_skills"].split(";") if s.strip()]
    assert len(skills) == 5


def test_build_row_formats_scores_and_tier():
    from icds.output.exporter import _build_row
    row = _build_row(make_candidate(), rank=3)
    assert row["rank"] == 3
    assert row["candidate_name"] == "Ada Lovelace"
    assert row["semantic_score_pct"] == "87.0%"
    assert row["llm_fit_score"] == "8/10"
    assert row["signal_score_pct"] == "72.0%"
    assert row["hybrid_score"] == 84.3
    assert row["recommendation_tier"] == "Highly Recommended"
    assert row["reasoning"] == "Semantic: 87% | LLM fit: 8/10 | Signals: 72%"


def test_build_row_handles_missing_optional_keys():
    from icds.output.exporter import _build_row
    row = _build_row({"candidate_id": "X", "hybrid_score": 10.0}, rank=1)
    assert row["candidate_id"] == "X"
    assert row["key_skills"] == ""
    assert row["recommendation_tier"] == "Not Recommended"


# ---------------------------------------------------------------------------
# remap_columns
# ---------------------------------------------------------------------------

def test_remap_columns_identity_on_empty_dict():
    from icds.output.exporter import remap_columns, CANONICAL_HEADERS
    assert remap_columns(CANONICAL_HEADERS, {}) == CANONICAL_HEADERS


def test_remap_columns_renames_selectively():
    from icds.output.exporter import remap_columns, CANONICAL_HEADERS
    out = remap_columns(CANONICAL_HEADERS, {"candidate_name": "Full Name"})
    assert "Full Name" in out
    assert "candidate_name" not in out
    assert out[0] == "rank"  # untouched columns unchanged
    assert len(out) == len(CANONICAL_HEADERS)


# ---------------------------------------------------------------------------
# export_to_csv
# ---------------------------------------------------------------------------

def test_export_creates_file_with_correct_header_order(tmp_path):
    from icds.output.exporter import export_to_csv, CANONICAL_HEADERS
    out = tmp_path / "ranked.csv"
    path = export_to_csv([make_candidate()], out, None, None)
    assert path.exists()
    rows = read_csv_rows(out)
    assert rows[0] == CANONICAL_HEADERS


def test_export_rank_column_is_sequential(tmp_path):
    from icds.output.exporter import export_to_csv
    cands = [make_candidate(candidate_id=f"C{i}", hybrid_score=90 - i) for i in range(3)]
    out = tmp_path / "r.csv"
    export_to_csv(cands, out, None, None)
    rows = read_csv_rows(out)
    assert [r[0] for r in rows[1:]] == ["1", "2", "3"]


def test_export_top_n_truncates_rows(tmp_path):
    from icds.output.exporter import export_to_csv
    cands = [make_candidate(candidate_id=f"C{i}") for i in range(5)]
    out = tmp_path / "r.csv"
    export_to_csv(cands, out, None, 2)
    rows = read_csv_rows(out)
    assert len(rows) == 1 + 2  # header + 2 data rows


def test_export_applies_column_remap(tmp_path):
    from icds.output.exporter import export_to_csv
    out = tmp_path / "r.csv"
    export_to_csv(
        [make_candidate()],
        out,
        {"candidate_name": "Full Name", "hybrid_score": "Score"},
        None,
    )
    header = read_csv_rows(out)[0]
    assert "Full Name" in header
    assert "Score" in header
    assert "candidate_name" not in header
    assert "hybrid_score" not in header


def test_export_creates_parent_directories(tmp_path):
    from icds.output.exporter import export_to_csv
    out = tmp_path / "nested" / "deep" / "r.csv"
    export_to_csv([make_candidate()], out, None, None)
    assert out.exists()


def test_export_is_utf8_with_non_ascii_names(tmp_path):
    from icds.output.exporter import export_to_csv
    out = tmp_path / "r.csv"
    export_to_csv([make_candidate(name="José Müller 北京")], out, None, None)
    text = out.read_text(encoding="utf-8")
    assert "José Müller 北京" in text


def test_export_empty_list_writes_header_only(tmp_path):
    from icds.output.exporter import export_to_csv, CANONICAL_HEADERS
    out = tmp_path / "r.csv"
    export_to_csv([], out, None, None)
    rows = read_csv_rows(out)
    assert len(rows) == 1
    assert rows[0] == CANONICAL_HEADERS


def test_export_returns_resolved_path(tmp_path):
    from icds.output.exporter import export_to_csv
    out = tmp_path / "r.csv"
    path = export_to_csv([make_candidate()], out, None, None)
    assert path == out.resolve()


# ---------------------------------------------------------------------------
# print_ranked_table
# ---------------------------------------------------------------------------

def test_print_ranked_table_prints_rank_header(capsys):
    from icds.output.exporter import print_ranked_table
    print_ranked_table([make_candidate()], top_n=10)
    captured = capsys.readouterr()
    assert "Rank" in captured.out


def test_print_ranked_table_empty_does_not_raise(capsys):
    from icds.output.exporter import print_ranked_table
    print_ranked_table([], top_n=10)
    captured = capsys.readouterr()
    assert "Rank" in captured.out
