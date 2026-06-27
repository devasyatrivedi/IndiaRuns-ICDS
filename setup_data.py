"""
One-time bootstrap: ingest all candidates from JSONL → SQLite → FAISS index.
Run once before starting the web app:
    python setup_data.py
"""
import json
import logging
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

JSONL_PATH = Path(
    "data/raw/bundle"
    "/[PUB] India_runs_data_and_ai_challenge"
    "/India_runs_data_and_ai_challenge"
    "/candidates.jsonl"
)

BATCH_SIZE = 500   # rows per DB commit + embedding batch


def load_records(path: Path, limit: int | None = None) -> list[dict]:
    records = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if limit and i >= limit:
                break
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def main(limit: int | None = None) -> None:
    if not JSONL_PATH.exists():
        log.error("candidates.jsonl not found at %s", JSONL_PATH)
        sys.exit(1)

    Path("data").mkdir(exist_ok=True)

    # ------------------------------------------------------------------ DB
    log.info("Setting up database …")
    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session
    from icds.ingestion.db import Base, ingest_to_db
    from icds.ingestion.cleaner import records_to_df, clean

    engine = create_engine("sqlite:///data/icds.db")
    Base.metadata.create_all(engine)

    log.info("Loading records from JSONL (limit=%s) …", limit or "all")
    all_records = load_records(JSONL_PATH, limit=limit)
    log.info("Loaded %d records.", len(all_records))

    # Ingest in batches
    total_ingested = 0
    for start in range(0, len(all_records), BATCH_SIZE):
        batch = all_records[start : start + BATCH_SIZE]
        df = clean(records_to_df(batch))
        with Session(engine) as session:
            ingest_to_db(df, session)
        total_ingested += len(df)
        log.info("  DB: %d / %d rows committed", total_ingested, len(all_records))

    log.info("Database ingestion complete. %d rows total.", total_ingested)

    # ------------------------------------------------------------------ FAISS
    log.info("Building FAISS index (this may take several minutes on CPU) …")
    from icds.ingestion.models import CandidateProfile
    from icds.ingestion.db import Candidate
    from icds.embeddings.faiss_store import FAISSStore

    # Load all candidate profiles from DB for embedding
    profiles: list[CandidateProfile] = []
    with Session(engine) as session:
        db_rows = session.query(Candidate).all()
        for row in db_rows:
            skills = json.loads(row.skills_json or "[]")
            profiles.append(CandidateProfile(
                candidate_id=row.candidate_id,
                name=row.name,
                current_title=row.current_title,
                about=row.about,
                skills_list=skills,
                years_of_experience=row.years_of_experience,
            ))

    log.info("Embedding %d profiles in chunks to avoid OOM …", len(profiles))
    _build_faiss_chunked(profiles)
    log.info("FAISS index saved to data/faiss.index")
    log.info("FAISS index saved to data/faiss.index")
    log.info("Done! You can now run: uvicorn icds.api.main:app --reload --port 8000")


def _build_faiss_chunked(profiles: list, chunk_size: int = 4000) -> None:
    """Embed profiles in chunks and build a single FAISS index incrementally."""
    import gc
    import faiss
    import numpy as np
    import torch
    from icds.embeddings.embedding_service import EmbeddingService
    from icds.embeddings.faiss_store import _candidate_text, DEFAULT_INDEX_PATH, DEFAULT_ID_MAP_PATH

    svc = EmbeddingService()
    dim = 384  # all-MiniLM-L6-v2 output dimension
    index = faiss.IndexFlatIP(dim)
    id_map: dict[int, str] = {}
    global_offset = 0

    for start in range(0, len(profiles), chunk_size):
        chunk = profiles[start : start + chunk_size]
        texts = [_candidate_text(c) for c in chunk]
        log.info("  Embedding chunk %d–%d …", start, start + len(chunk))
        vecs = svc.embed_batch(texts, show_progress=True)
        # Ensure float32 numpy array on CPU
        if not isinstance(vecs, np.ndarray):
            vecs = np.array(vecs, dtype="float32")
        else:
            vecs = vecs.astype("float32", copy=False)
        faiss.normalize_L2(vecs)
        index.add(vecs)
        for i, c in enumerate(chunk):
            id_map[global_offset + i] = c.candidate_id
        global_offset += len(chunk)
        log.info("  FAISS index now has %d entries.", index.ntotal)
        # Free GPU memory between chunks
        del vecs, texts
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    DEFAULT_INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(DEFAULT_INDEX_PATH))
    with open(DEFAULT_ID_MAP_PATH, "w", encoding="utf-8") as f:
        json.dump(id_map, f)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None,
                        help="Only ingest first N records (default: all 100k)")
    parser.add_argument("--faiss-only", action="store_true",
                        help="Skip DB ingestion, only rebuild the FAISS index from existing DB")
    args = parser.parse_args()

    if args.faiss_only:
        import json as _json
        from sqlalchemy import create_engine
        from sqlalchemy.orm import Session
        from icds.ingestion.db import Candidate
        from icds.ingestion.models import CandidateProfile
        engine = create_engine("sqlite:///data/icds.db")
        profiles = []
        with Session(engine) as session:
            db_rows = session.query(Candidate).all()
            for row in db_rows:
                skills = _json.loads(row.skills_json or "[]")
                profiles.append(CandidateProfile(
                    candidate_id=row.candidate_id,
                    name=row.name,
                    current_title=row.current_title,
                    about=row.about,
                    skills_list=skills,
                    years_of_experience=row.years_of_experience,
                ))
        log.info("Loaded %d profiles from DB for FAISS rebuild.", len(profiles))
        _build_faiss_chunked(profiles)
        log.info("Done. Run: uvicorn icds.api.main:app --reload --port 8000")
    else:
        main(limit=args.limit)
