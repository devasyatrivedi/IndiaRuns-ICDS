"""ICDS ranking pipeline — produces a valid 4-column submission CSV.

Wires the existing sprint modules (FAISS, LLMRanker) with the new
FeatureScorer, HoneypotDetector, and submission_writer.

Usage:
    python rank.py --sample --out output/ranked_candidates.csv
    python rank.py --candidates data/candidates.jsonl --out output/ranked_candidates.csv
    python rank.py --jd path/to/jd.txt --out output/ranked_candidates.csv

No network access required. No GPU required.
"""

import argparse
import gzip
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

# Prevent OpenMP duplicate-runtime segfault on Windows when torch + faiss-cpu
# are loaded together.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("rank")

BUNDLE_ROOT = Path(
    "data/raw/bundle"
    "/[PUB] India_runs_data_and_ai_challenge"
    "/India_runs_data_and_ai_challenge"
)
DEFAULT_OUTPUT = Path("output/ranked_candidates.csv")
SAMPLE_PATH = BUNDLE_ROOT / "sample_candidates.json"
FULL_PATH = BUNDLE_ROOT / "candidates.jsonl"
FULL_PATH_GZ = BUNDLE_ROOT / "candidates.jsonl.gz"

DEFAULT_INDEX_PATH = Path("data/faiss.index")
DEFAULT_ID_MAP_PATH = Path("data/faiss_id_map.json")


def load_jd(path: Path) -> str:
    """Load job description from .txt, .md, or .docx file."""
    if path.suffix.lower() == ".docx":
        try:
            from docx import Document

            doc = Document(path)
            return "\n".join([p.text for p in doc.paragraphs if p.text.strip()])
        except ImportError:
            logger.error("python-docx not installed; cannot read .docx")
            raise
    return path.read_text(encoding="utf-8")


def load_candidates(path: Path) -> list[dict]:
    """Load candidates from JSON or JSONL file (plain or gzipped)."""
    if path.suffix.lower() == ".json":
        with open(path, encoding="utf-8") as f:
            return json.load(f)

    opener: Any = gzip.open if str(path).endswith(".gz") else open
    candidates: list[dict] = []
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                candidates.append(json.loads(line))
    return candidates


def _build_faiss_index(
    candidates: list[dict],
    index_path: Path = DEFAULT_INDEX_PATH,
    id_map_path: Path = DEFAULT_ID_MAP_PATH,
) -> None:
    """Build and save a FAISS index from raw candidate dicts."""
    from icds.embeddings.faiss_store import FAISSStore
    from icds.ingestion.models import CandidateProfile

    profiles: list[CandidateProfile] = []
    for c in candidates:
        skills = [s["name"] for s in c.get("skills", []) if isinstance(s, dict)]
        p = c.get("profile", {})
        profiles.append(
            CandidateProfile(
                candidate_id=c["candidate_id"],
                name=p.get("anonymized_name", ""),
                current_title=p.get("current_title", ""),
                about=p.get("summary", ""),
                skills_list=skills,
                years_of_experience=p.get("years_of_experience", 0.0),
            )
        )

    store = FAISSStore(index_path=index_path, id_map_path=id_map_path)
    store.build(profiles)
    store.save()
    logger.info("FAISS index built with %d candidates.", len(profiles))


def _build_profile_text(c: dict) -> str:
    """Build a compact text summary for the LLM ranker."""
    p = c.get("profile", {})
    skills = [s["name"] for s in c.get("skills", []) if isinstance(s, dict)]
    skills_str = ", ".join(skills[:10])
    summary = (p.get("summary", "") or "")[:300]
    return (
        f"{p.get('anonymized_name', '')} | {p.get('current_title', '')} | "
        f"{p.get('years_of_experience', 0.0):.1f} years | "
        f"Skills: {skills_str} | {summary}"
    )


def run_pipeline(
    candidates: list[dict],
    jd_text: str,
    use_cache: bool = True,
    faiss_top_k: int = 500,
    llm_top_k: int = 200,
    final_top_n: int = 100,
) -> list[dict]:
    """Run the full two-phase ranking pipeline.

    Returns a list of dicts ready for write_submission (up to ``final_top_n`` items).
    """
    # Force CPU-only for torch (prevents OOM on small GPUs)
    import torch

    torch.cuda.is_available = lambda: False

    from icds.embeddings.embedding_service import EmbeddingService
    from icds.embeddings.faiss_store import FAISSStore
    from icds.ranking.llm_ranker import LLMRanker
    from icds.scoring.feature_scorer import FeatureScorer
    from icds.scoring.honeypot import HoneypotDetector

    # ------------------------------------------------------------------ Phase 1 · FAISS
    if use_cache and DEFAULT_INDEX_PATH.exists() and DEFAULT_ID_MAP_PATH.exists():
        logger.info("Loading existing FAISS index …")
        store = FAISSStore(
            index_path=DEFAULT_INDEX_PATH,
            id_map_path=DEFAULT_ID_MAP_PATH,
            embedding_service=EmbeddingService(),
        )
        store.load()
    else:
        logger.info("Building FAISS index from %d candidates …", len(candidates))
        _build_faiss_index(candidates)
        store = FAISSStore(
            index_path=DEFAULT_INDEX_PATH,
            id_map_path=DEFAULT_ID_MAP_PATH,
            embedding_service=EmbeddingService(),
        )
        store.load()

    logger.info("FAISS query: top-%d", faiss_top_k)
    faiss_results = store.query(jd_text, k=faiss_top_k)

    candidate_map = {c["candidate_id"]: c for c in candidates}
    top_candidates: list[dict] = []
    for r in faiss_results:
        cid = r["candidate_id"]
        if cid in candidate_map:
            c = candidate_map[cid]
            c["cosine_score"] = r["score"]
            top_candidates.append(c)

    logger.info("FAISS returned %d candidates.", len(top_candidates))

    # ------------------------------------------------------------------ Honeypot filter
    detector = HoneypotDetector()
    filtered = [c for c in top_candidates if not detector.is_honeypot(c)]
    logger.info(
        "Honeypot filter removed %d; %d remain.",
        len(top_candidates) - len(filtered),
        len(filtered),
    )

    # ------------------------------------------------------------------ Phase 2 · Feature + LLM
    feature_scorer = FeatureScorer()
    for c in filtered:
        c["feature_score"] = feature_scorer.score(c)
        c["matched_skills_count"] = feature_scorer.matched_skills_count(c)

    # Select candidates for LLM re-ranking
    llm_pool = filtered[:llm_top_k]
    logger.info("LLM re-ranking pool size: %d", len(llm_pool))

    ranker = LLMRanker()
    profile_texts = [_build_profile_text(c) for c in llm_pool]
    llm_scores = ranker.score_batch(jd_text, profile_texts)

    # Hybrid scoring
    for c, llm in zip(llm_pool, llm_scores):
        c["llm_score"] = llm
        c["hybrid_score"] = round(
            c["cosine_score"] * 0.35
            + (llm / 10.0) * 0.35
            + c["feature_score"] * 0.30,
            4,
        )

    # Sort by hybrid_score descending, tie-break by candidate_id ascending
    llm_pool.sort(key=lambda x: (-x["hybrid_score"], x["candidate_id"]))

    # Prepare final output candidates
    final: list[dict] = []
    for c in llm_pool[:final_top_n]:
        p = c.get("profile", {})
        signals = c.get("redrob_signals", {})
        final.append({
            "candidate_id": c["candidate_id"],
            "hybrid_score": c["hybrid_score"],
            "current_title": p.get("current_title", ""),
            "years_of_experience": p.get("years_of_experience", 0.0),
            "matched_skills_count": c.get("matched_skills_count", 0),
            "recruiter_response_rate": signals.get("recruiter_response_rate", 0.0),
        })

    return final


def main() -> None:
    parser = argparse.ArgumentParser(description="ICDS candidate ranking pipeline.")
    parser.add_argument("--candidates", type=str, help="Path to candidates JSON or JSONL.")
    parser.add_argument("--jd", type=str, help="Path to job description file.")
    parser.add_argument("--out", type=str, default=str(DEFAULT_OUTPUT), help="Output CSV path.")
    parser.add_argument("--no-cache", action="store_true", help="Rebuild FAISS index even if cached.")
    parser.add_argument("--sample", action="store_true", help="Use sample_candidates.json.")
    parser.add_argument("--faiss-top-k", type=int, default=500, help="FAISS retrieval size (default 500).")
    parser.add_argument("--llm-top-k", type=int, default=200, help="LLM re-ranking pool size (default 200).")
    args = parser.parse_args()

    # Resolve candidate source
    if args.sample:
        candidate_path = SAMPLE_PATH
    elif args.candidates:
        candidate_path = Path(args.candidates)
    else:
        candidate_path = FULL_PATH if FULL_PATH.exists() else FULL_PATH_GZ

    # Resolve JD source
    if args.jd:
        jd_path = Path(args.jd)
    else:
        jd_txt = BUNDLE_ROOT / "job_description.md"
        jd_docx = BUNDLE_ROOT / "job_description.docx"
        if jd_txt.exists():
            jd_path = jd_txt
        elif jd_docx.exists():
            jd_path = jd_docx
        else:
            logger.error("No job description found in bundle.")
            sys.exit(1)

    logger.info("Loading candidates from %s …", candidate_path)
    candidates = load_candidates(candidate_path)
    logger.info("Loaded %d candidates.", len(candidates))

    logger.info("Loading job description from %s …", jd_path)
    jd_text = load_jd(jd_path)
    logger.info("JD length: %d chars.", len(jd_text))

    logger.info("Running ranking pipeline …")
    ranked = run_pipeline(
        candidates,
        jd_text,
        use_cache=not args.no_cache,
        faiss_top_k=args.faiss_top_k,
        llm_top_k=args.llm_top_k,
    )
    logger.info("Pipeline produced %d ranked candidates.", len(ranked))

    from icds.output.submission_writer import write_submission
    output_path = write_submission(ranked, Path(args.out))
    logger.info("Submission written to %s", output_path)


if __name__ == "__main__":
    main()
