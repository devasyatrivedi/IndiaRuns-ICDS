"""Sprint 2 — FAISS index wrapper for candidate semantic search."""
import json
import logging
from pathlib import Path

import faiss
import numpy as np

from icds.embeddings.embedding_service import EmbeddingService
from icds.ingestion.models import CandidateProfile

logger = logging.getLogger(__name__)

DEFAULT_INDEX_PATH = Path("data/faiss.index")
DEFAULT_ID_MAP_PATH = Path("data/faiss_id_map.json")


def _candidate_text(profile: CandidateProfile) -> str:
    skills = " ".join(profile.skills_list)
    return f"{profile.name} {profile.current_title} {skills} {profile.about}".strip()


class FAISSStore:
    def __init__(
        self,
        index_path: Path = DEFAULT_INDEX_PATH,
        id_map_path: Path = DEFAULT_ID_MAP_PATH,
        embedding_service: EmbeddingService | None = None,
    ) -> None:
        self._index_path = Path(index_path)
        self._id_map_path = Path(id_map_path)
        self._svc = embedding_service or EmbeddingService()
        self._index: faiss.Index | None = None
        self._id_map: dict[int, str] = {}  # int position → candidate_id

    def build(self, candidates: list[CandidateProfile]) -> None:
        texts = [_candidate_text(c) for c in candidates]
        vecs = self._svc.embed_batch(texts, show_progress=True)
        faiss.normalize_L2(vecs)

        dim = vecs.shape[1]
        self._index = faiss.IndexFlatIP(dim)
        self._index.add(vecs)
        self._id_map = {i: c.candidate_id for i, c in enumerate(candidates)}
        logger.info("FAISS index built with %d candidates.", len(candidates))

    def save(self) -> None:
        if self._index is None:
            raise RuntimeError("Index has not been built. Call build() first.")
        self._index_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(self._index_path))
        with open(self._id_map_path, "w", encoding="utf-8") as f:
            json.dump(self._id_map, f)
        logger.info("FAISS index saved to %s", self._index_path)

    def load(self) -> None:
        self._index = faiss.read_index(str(self._index_path))
        with open(self._id_map_path, encoding="utf-8") as f:
            raw = json.load(f)
        self._id_map = {int(k): v for k, v in raw.items()}
        logger.info("FAISS index loaded from %s (%d entries)", self._index_path, len(self._id_map))

    def query(self, jd_text: str, k: int = 50) -> list[dict]:
        if self._index is None:
            raise RuntimeError("Index not loaded. Call build() or load() first.")
        vec = self._svc.embed(jd_text).reshape(1, -1)
        faiss.normalize_L2(vec)

        actual_k = min(k, self._index.ntotal)
        if actual_k == 0:
            return []

        scores, indices = self._index.search(vec, actual_k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            candidate_id = self._id_map.get(int(idx))
            if candidate_id is not None:
                results.append({"candidate_id": candidate_id, "score": float(score)})
        return results
