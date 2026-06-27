"""Sprint 4 — Hybrid scorer: blends cosine similarity, LLM fit, and behavioral signals."""
import logging

logger = logging.getLogger(__name__)


class HybridScorer:
    WEIGHTS = {"cosine": 0.40, "llm": 0.40, "signal": 0.20}

    def rank(
        self,
        candidates: list[dict],
        top_n: int = 10,
    ) -> list[dict]:
        """Score and rank candidates.

        Each candidate dict must have:
          - candidate_id: str
          - cosine_score: float  (0.0–1.0, from FAISS inner product)
          - llm_score: int       (0–10, from LLMRanker)
          - signal_score: float  (raw behavioral aggregate; normalised internally)

        Returns top_n dicts sorted by hybrid_score descending.
        """
        if not candidates:
            return []

        sig_values = [c["signal_score"] for c in candidates]
        sig_lo = min(sig_values)
        sig_hi = max(sig_values)

        scored = []
        for c in candidates:
            cos = self._norm(c["cosine_score"], 0.0, 1.0)
            llm = self._norm(c["llm_score"], 0, 10)
            sig = self._norm(c["signal_score"], sig_lo, sig_hi)

            hybrid = (
                cos * self.WEIGHTS["cosine"]
                + llm * self.WEIGHTS["llm"]
                + sig * self.WEIGHTS["signal"]
            ) * 100

            scored.append({
                **c,
                "hybrid_score": round(hybrid, 1),
                "explanation_line": (
                    f"Semantic: {cos:.0%} | LLM fit: {c['llm_score']}/10 | Signals: {sig:.0%}"
                ),
            })

        return sorted(scored, key=lambda x: x["hybrid_score"], reverse=True)[:top_n]

    @staticmethod
    def _norm(value: float, lo: float, hi: float) -> float:
        if hi == lo:
            return 0.0
        return max(0.0, min(1.0, (value - lo) / (hi - lo)))
