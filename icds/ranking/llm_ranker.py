"""Sprint 3 — flan-t5-base LLM ranker."""
import logging
import re

import torch
from tqdm import tqdm
from transformers import pipeline

from icds.ranking.prompts import RANKER_PROMPT

logger = logging.getLogger(__name__)

_DIGIT_RE = re.compile(r"\b(10|[0-9])\b")
_DEVICE = 0 if torch.cuda.is_available() else -1  # 0 = first GPU, -1 = CPU


class LLMRanker:
    MODEL_NAME = "google/flan-t5-base"

    def __init__(self) -> None:
        self._pipe = pipeline(
            "text2text-generation",
            model=self.MODEL_NAME,
            device=_DEVICE,
        )
        device_name = torch.cuda.get_device_name(0) if _DEVICE == 0 else "CPU"
        logger.info("LLMRanker loaded on %s", device_name)

    def _parse_score(self, text: str) -> int:
        m = _DIGIT_RE.search(text)
        if not m:
            logger.warning("Could not parse score from: %r — defaulting to 5", text)
            return 5
        return int(m.group(1))

    def score_one(self, jd: str, profile_text: str) -> int:
        prompt = RANKER_PROMPT.format(jd=jd, profile=profile_text)
        out = self._pipe(prompt, max_new_tokens=32)[0]["generated_text"]
        return self._parse_score(out)

    def score_batch(self, jd: str, profile_texts: list[str]) -> list[int]:
        return [
            self.score_one(jd, p)
            for p in tqdm(profile_texts, desc="LLM ranking")
        ]
