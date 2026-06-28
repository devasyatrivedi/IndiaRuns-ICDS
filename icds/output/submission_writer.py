"""Submission CSV writer — 4-column format for the hackathon."""

import csv
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

REQUIRED_HEADER = ["candidate_id", "rank", "score", "reasoning"]


def build_reasoning(candidate: dict) -> str:
    """Build a fact-based reasoning string from the candidate's parsed data.

    Uses only fields present in the candidate dict (no internal score labels).
    """
    title = candidate.get("current_title", "Unknown")
    years = float(candidate.get("years_of_experience", 0.0))
    matched = int(candidate.get("matched_skills_count", 0))
    response_rate = float(candidate.get("recruiter_response_rate", 0.0))
    return (
        f"{title} with {years:.1f} yrs; "
        f"{matched} required skills matched; "
        f"response rate {response_rate:.2f}."
    )


def write_submission(
    ranked_candidates: list[dict],
    output_path: Path,
) -> Path:
    """Write the ranked candidates to a UTF-8 submission CSV.

    Args:
        ranked_candidates: List of dicts with keys:
            candidate_id, hybrid_score, current_title,
            years_of_experience, matched_skills_count, recruiter_response_rate.
        output_path: Path to write the CSV to.

    Returns:
        The resolved output path.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Ensure exactly 100 rows (or fewer if pool is smaller)
    selected = ranked_candidates[:100]

    # Ensure non-increasing by hybrid_score, tie-break by candidate_id ascending
    selected.sort(key=lambda x: (-float(x.get("hybrid_score", 0.0)), x.get("candidate_id", "")))

    with open(output_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(REQUIRED_HEADER)
        for rank, c in enumerate(selected, start=1):
            reasoning = build_reasoning(c)
            score = float(c.get("hybrid_score", 0.0))
            writer.writerow([
                c.get("candidate_id", ""),
                rank,
                round(score, 4),
                reasoning,
            ])

    resolved = output_path.resolve()
    logger.info("Wrote %d candidates to %s", len(selected), resolved)
    return resolved
