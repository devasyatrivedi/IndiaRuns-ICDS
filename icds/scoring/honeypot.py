"""Honeypot detector for impossible candidate profiles."""

import logging

logger = logging.getLogger(__name__)


class HoneypotDetector:
    """Detect impossible or suspicious candidate profiles that should be excluded."""

    def is_honeypot(self, candidate: dict) -> bool:
        """Return True if the candidate profile is impossible or suspicious."""
        profile = candidate.get("profile", {})
        signals = candidate.get("redrob_signals", {})

        years = profile.get("years_of_experience", 0.0)
        if years < 0 or years > 50:
            return True

        # Validate rates are in [0, 1] (allow -1 as a missing-data sentinel)
        for rate_key in (
            "recruiter_response_rate",
            "interview_completion_rate",
            "offer_acceptance_rate",
        ):
            rate = signals.get(rate_key, 0.0)
            if rate < -1 or rate > 1:
                return True

        completeness = signals.get("profile_completeness_score", 0.0)
        if completeness < 0 or completeness > 100:
            return True

        github = signals.get("github_activity_score", 0.0)
        if github < -1 or github > 100:
            return True

        # Keyword-stuffing detector: many skills with zero endorsements
        skills = candidate.get("skills", [])
        if len(skills) > 30:
            zero_endorsement = sum(
                1 for s in skills if isinstance(s, dict) and s.get("endorsements", 0) == 0
            )
            if zero_endorsement > len(skills) * 0.8:
                return True

        return False
