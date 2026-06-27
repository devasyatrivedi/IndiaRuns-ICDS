"""Sprint 7 — CSV exporter and console table for ranked candidates.

Consumes the per-candidate dicts produced by ``HybridScorer.rank()`` and writes
a recruiter-facing CSV with a fixed 12-column schema. Pure formatting only — no
scoring logic lives here.
"""
import csv
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

# Fixed output schema — order is contractual, do not reorder.
CANONICAL_HEADERS = [
    "rank",
    "candidate_id",
    "candidate_name",
    "current_title",
    "years_of_experience",
    "key_skills",
    "hybrid_score",
    "semantic_score_pct",
    "llm_fit_score",
    "signal_score_pct",
    "recommendation_tier",
    "reasoning",
]

MAX_KEY_SKILLS = 5
TIER_HIGHLY = 80.0
TIER_RECOMMENDED = 60.0
TIER_CONSIDER = 40.0


def _tier(hybrid_score: float) -> str:
    """Map a 0–100 hybrid score to a recommendation tier."""
    if hybrid_score >= TIER_HIGHLY:
        return "Highly Recommended"
    if hybrid_score >= TIER_RECOMMENDED:
        return "Recommended"
    if hybrid_score >= TIER_CONSIDER:
        return "Consider"
    return "Not Recommended"


def _build_row(candidate: dict, rank: int) -> dict:
    """Build one canonical CSV row dict from a ranked-candidate dict."""
    skills = candidate.get("skills_list") or []
    key_skills = "; ".join(str(s) for s in skills[:MAX_KEY_SKILLS])
    hybrid = round(float(candidate.get("hybrid_score", 0.0)), 1)

    return {
        "rank": rank,
        "candidate_id": candidate.get("candidate_id", ""),
        "candidate_name": candidate.get("name", ""),
        "current_title": candidate.get("current_title", ""),
        "years_of_experience": candidate.get("years_of_experience", ""),
        "key_skills": key_skills,
        "hybrid_score": hybrid,
        "semantic_score_pct": f"{float(candidate.get('cosine_score', 0.0)):.1%}",
        "llm_fit_score": f"{int(candidate.get('llm_score', 0))}/10",
        "signal_score_pct": f"{float(candidate.get('signal_score', 0.0)):.1%}",
        "recommendation_tier": _tier(hybrid),
        "reasoning": candidate.get("explanation_line", ""),
    }


def remap_columns(headers: list[str], column_remap: dict | None) -> list[str]:
    """Rename headers via ``column_remap`` without touching unlisted columns."""
    column_remap = column_remap or {}
    return [column_remap.get(h, h) for h in headers]


def export_to_csv(
    ranked: list[dict],
    output_path,
    column_remap: dict | None = None,
    top_n: int | None = None,
) -> Path:
    """Write ranked candidates to a UTF-8 CSV. Returns the resolved Path written.

    - ``rank`` is a sequential integer starting at 1.
    - ``top_n`` truncates the list when provided; ``None`` writes all rows.
    - ``column_remap`` renames headers only — row values are untouched.
    - Parent directories are created automatically.
    """
    column_remap = column_remap or {}
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    selected = ranked if top_n is None else ranked[:top_n]
    built_rows = [_build_row(c, i + 1) for i, c in enumerate(selected)]

    final_headers = remap_columns(CANONICAL_HEADERS, column_remap)
    out_rows = [
        {column_remap.get(key, key): value for key, value in row.items()}
        for row in built_rows
    ]

    with open(output_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=final_headers)
        writer.writeheader()
        writer.writerows(out_rows)

    resolved = output_path.resolve()
    logger.info("Exported %d ranked candidates to %s", len(out_rows), resolved)
    return resolved


def print_ranked_table(ranked: list[dict], top_n: int = 10) -> None:
    """Pretty-print the top ranked candidates to stdout."""
    rows = ranked[:top_n]
    header = (
        f"{'Rank':>4}  {'Name':<24}  {'Title':<28}  "
        f"{'Score':>6}  {'Tier':<18}  Reasoning"
    )
    print()
    print(header)
    print("-" * len(header))
    for i, c in enumerate(rows, start=1):
        name = str(c.get("name", ""))[:24]
        title = str(c.get("current_title", ""))[:28]
        score = round(float(c.get("hybrid_score", 0.0)), 1)
        tier = _tier(score)
        reasoning = str(c.get("explanation_line", ""))
        print(
            f"{i:>4}  {name:<24}  {title:<28}  "
            f"{score:>6}  {tier:<18}  {reasoning}"
        )
    print()
