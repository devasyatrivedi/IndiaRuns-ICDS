"""Sprint 6 — Feedback-based re-ranker."""

PENALTY = 0.85


class Reranker:
    def apply(self, candidates: list[dict], neg_history: set[str]) -> list[dict]:
        """Apply 0.85 penalty to negatively-flagged candidates and re-sort."""
        result = []
        for c in candidates:
            score = c["hybrid_score"]
            if c["candidate_id"] in neg_history:
                score = round(score * PENALTY, 1)
            result.append({**c, "hybrid_score": score})
        return sorted(result, key=lambda x: x["hybrid_score"], reverse=True)
