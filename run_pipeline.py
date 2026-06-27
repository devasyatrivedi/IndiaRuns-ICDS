"""ICDS end-to-end pipeline CLI.

Wires the existing sprint modules into one command that turns a job description
into a ranked candidate shortlist CSV. This script orchestrates only — every
piece of real logic (download, clean, ingest, embed, rank, score, rerank,
export) lives in its sprint module and is called, never re-implemented.

Usage:
    python run_pipeline.py --jd jd_input.txt
    python run_pipeline.py --jd-text "Senior NLP engineer ..." --top-n 5
    python run_pipeline.py --jd jd_input.txt --remap "candidate_name=Full Name"
"""
import argparse
import json
import logging
import os
import sys
from pathlib import Path

# faiss-cpu and torch/transformers each ship their own OpenMP runtime; loading
# both in one process segfaults on Windows. Allowing the duplicate runtime
# defuses that crash. Must be set before any of those libraries are imported.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("run_pipeline")

DB_URL = "sqlite:///data/icds.db"
RAW_ZIP = Path("data/raw/candidates.csv")          # gdown-saved bundle (a ZIP)
FAISS_INDEX = Path("data/faiss.index")
DEFAULT_OUTPUT = Path("output/ranked_candidates.csv")
FAISS_TOP_K = 50

# Behavioral columns blended into the 0–1 signal score (documented per CLAUDE.md).
SIGNAL_COLUMNS = (
    "profile_completeness_score",
    "recruiter_response_rate",
    "interview_completion_rate",
    "offer_acceptance_rate",
)


def _layer(n: int, name: str) -> None:
    log.info("═══ Layer %d · %s ═══", n, name)


def _signal_score(candidate) -> float:
    """Average of clamped [0,1] behavioral rates → a single 0–1 signal score."""
    vals = [
        min(max(float(getattr(candidate, col, 0.0) or 0.0), 0.0), 1.0)
        for col in SIGNAL_COLUMNS
    ]
    return round(sum(vals) / len(vals), 4) if vals else 0.0


def _profile_text(candidate) -> str:
    """LLM-facing profile string for one candidate."""
    skills = json.loads(candidate.skills_json or "[]")
    about = (candidate.about or "")[:300]
    return (
        f"{candidate.name} | {candidate.current_title} | "
        f"{float(candidate.years_of_experience or 0.0):.0f} years | "
        f"Skills: {skills[:10]} | {about}"
    )


def parse_remap(remap_str: str) -> dict:
    """Parse 'KEY=VALUE,KEY2=VALUE2' into a header-rename dict."""
    remap: dict[str, str] = {}
    if not remap_str:
        return remap
    for pair in remap_str.split(","):
        pair = pair.strip()
        if not pair:
            continue
        if "=" not in pair:
            raise ValueError(f"Invalid --remap entry (expected KEY=VALUE): {pair!r}")
        key, value = pair.split("=", 1)
        remap[key.strip()] = value.strip()
    return remap


def read_jd(args) -> str:
    """Resolve the job description text from --jd / --jd-text / default file."""
    if args.jd_text:
        return args.jd_text.strip()
    if args.jd:
        return Path(args.jd).read_text(encoding="utf-8").strip()
    default = Path("jd_input.txt")
    if default.exists():
        log.info("No --jd/--jd-text given; using default jd_input.txt")
        return default.read_text(encoding="utf-8").strip()
    raise SystemExit("No job description provided. Use --jd FILE or --jd-text TEXT.")


def run(jd_text, top_n, output_path, column_remap, force_download, force_reindex):
    # Pin the pipeline to CPU. The sprint modules pick their device from
    # torch.cuda.is_available() at import time; on a small (4 GB) laptop GPU,
    # holding MiniLM + flan-t5-base together OOMs and hard-aborts during model
    # load. CPU inference is deterministic and within the locked CPU-only
    # constraints. Patch before any icds module (which imports torch) loads.
    import torch
    torch.cuda.is_available = lambda: False

    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session

    from icds.ingestion.db import Base, Candidate, ingest_to_db
    from icds.ingestion.cleaner import inspect_schema, records_to_df, clean
    from icds.ingestion.downloader import download_dataset
    from icds.ingestion.models import CandidateProfile
    from icds.embeddings.embedding_service import EmbeddingService
    from icds.embeddings.faiss_store import FAISSStore
    from icds.ranking.llm_ranker import LLMRanker
    from icds.scoring.hybrid_scorer import HybridScorer
    from icds.output.exporter import export_to_csv, print_ranked_table

    Path("data").mkdir(exist_ok=True)
    engine = create_engine(DB_URL)
    Base.metadata.create_all(engine)

    # --- Layer 1 · Dataset download --------------------------------------
    _layer(1, "Dataset download")
    if force_download and RAW_ZIP.exists():
        RAW_ZIP.unlink()
        log.info("Removed cached dataset (--force-download).")
    jsonl_path = download_dataset()
    log.info("Dataset ready at %s", jsonl_path)

    # --- Layer 2 · Clean & ingest ----------------------------------------
    _layer(2, "Clean & ingest")
    with Session(engine) as session:
        existing = session.query(Candidate).count()
    if existing == 0:
        report = inspect_schema(jsonl_path)
        log.info("Discovered profile fields: %s", report.get("profile_fields"))
        # inspect_schema only samples; reuse it to load every record for cleaning.
        all_records = inspect_schema(jsonl_path, sample_size=10_000_000)["sample_records"]
        cleaned_df = clean(records_to_df(all_records))
        with Session(engine) as session:
            ingest_to_db(cleaned_df, session)
        log.info("Ingested %d candidates into the DB.", len(cleaned_df))
    else:
        log.info("DB already populated (%d candidates) — skipping ingestion.", existing)

    # --- Layer 3 · Embeddings & FAISS search -----------------------------
    _layer(3, "Embeddings & FAISS search")
    store = FAISSStore(embedding_service=EmbeddingService())
    if force_reindex or not FAISS_INDEX.exists():
        log.info("Building FAISS index from DB candidates …")
        with Session(engine) as session:
            rows = session.query(Candidate).all()
            profiles = [
                CandidateProfile(
                    candidate_id=r.candidate_id,
                    name=r.name,
                    current_title=r.current_title,
                    about=r.about,
                    skills_list=json.loads(r.skills_json or "[]"),
                    years_of_experience=r.years_of_experience,
                )
                for r in rows
            ]
        store.build(profiles)
        store.save()
    else:
        store.load()

    neighbours = store.query(jd_text, k=FAISS_TOP_K)
    log.info("FAISS returned %d neighbours.", len(neighbours))
    if not neighbours:
        return []

    cand_ids = [n["candidate_id"] for n in neighbours]
    cosine_map = {n["candidate_id"]: n["score"] for n in neighbours}
    with Session(engine) as session:
        db_candidates = (
            session.query(Candidate)
            .filter(Candidate.candidate_id.in_(cand_ids))
            .all()
        )
    if not db_candidates:
        return []

    # --- Layer 4 · LLM fit scoring ---------------------------------------
    _layer(4, "LLM fit scoring")
    ranker = LLMRanker()
    profile_texts = [_profile_text(c) for c in db_candidates]
    llm_scores = ranker.score_batch(jd_text, profile_texts)

    # --- Layer 5 · Hybrid scoring ----------------------------------------
    _layer(5, "Hybrid scoring")
    candidates_for_scorer = [
        {
            "candidate_id": cand.candidate_id,
            "name": cand.name,
            "current_title": cand.current_title,
            "years_of_experience": cand.years_of_experience,
            "skills_list": json.loads(cand.skills_json or "[]"),
            "cosine_score": cosine_map.get(cand.candidate_id, 0.0),
            "llm_score": llm,
            "signal_score": _signal_score(cand),
        }
        for cand, llm in zip(db_candidates, llm_scores)
    ]
    ranked = HybridScorer().rank(candidates_for_scorer, top_n=top_n)
    log.info("Hybrid-scored %d candidates; kept top %d.", len(candidates_for_scorer), len(ranked))

    # --- Layer 6 · Feedback re-ranking (optional) ------------------------
    _layer(6, "Feedback re-ranking")
    try:
        from icds.feedback.feedback_store import FeedbackBase, FeedbackStore, make_jd_hash
        from icds.feedback.reranker import Reranker

        FeedbackBase.metadata.create_all(engine)
        with Session(engine) as session:
            negatives = FeedbackStore(session).negative_candidates_for_jd(make_jd_hash(jd_text))
        ranked = Reranker().apply(ranked, negatives)
        log.info("Applied feedback penalties (%d negatively-flagged candidates).", len(negatives))
    except ImportError:
        log.info("Feedback module unavailable — skipping re-ranking.")

    # --- Layer 7 · Export & report ---------------------------------------
    _layer(7, "Export & report")
    written = export_to_csv(ranked, output_path, column_remap)
    log.info("Ranked shortlist written to %s", written)
    print_ranked_table(ranked)
    return ranked


def main() -> None:
    parser = argparse.ArgumentParser(description="ICDS end-to-end ranking pipeline.")
    jd_group = parser.add_mutually_exclusive_group()
    jd_group.add_argument("--jd", type=str, help="Path to a .txt job description file.")
    jd_group.add_argument("--jd-text", type=str, help="Inline job description string.")
    parser.add_argument("--top-n", type=int, default=10, help="Shortlist size (default 10).")
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT),
                        help="Output CSV path (default output/ranked_candidates.csv).")
    parser.add_argument("--remap", type=str, default="",
                        help='Comma-separated KEY=VALUE header renames.')
    parser.add_argument("--force-download", action="store_true",
                        help="Re-download the dataset even if it already exists.")
    parser.add_argument("--force-reindex", action="store_true",
                        help="Rebuild the FAISS index even if it already exists.")
    args = parser.parse_args()

    jd_text = read_jd(args)
    if not jd_text:
        log.error("Job description is empty.")
        sys.exit(1)
    column_remap = parse_remap(args.remap)

    ranked = run(
        jd_text=jd_text,
        top_n=args.top_n,
        output_path=Path(args.output),
        column_remap=column_remap,
        force_download=args.force_download,
        force_reindex=args.force_reindex,
    )

    if not ranked:
        log.error("Pipeline produced zero results — nothing to export.")
        sys.exit(1)

    log.info("Pipeline complete — %d candidates exported.", len(ranked))


if __name__ == "__main__":
    main()
