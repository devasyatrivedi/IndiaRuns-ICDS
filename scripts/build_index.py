"""Build a standalone FAISS index from a candidate JSON/JSONL file.

Usage:
    python scripts/build_index.py --input data/candidates.jsonl
    python scripts/build_index.py --input data/sample_candidates.json
"""

import json
import sys
from pathlib import Path

# Add project root to path so icds imports work
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from icds.embeddings.faiss_store import FAISSStore
from icds.ingestion.models import CandidateProfile


def load_candidates(path: Path) -> list[dict]:
    """Load candidates from JSON or JSONL file."""
    if path.suffix.lower() == ".json":
        with open(path, encoding="utf-8") as f:
            return json.load(f)

    candidates: list[dict] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                candidates.append(json.loads(line))
    return candidates


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Build FAISS index from candidates.")
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to candidates file (JSON or JSONL).",
    )
    parser.add_argument(
        "--index",
        type=str,
        default="data/faiss.index",
        help="Output FAISS index path.",
    )
    parser.add_argument(
        "--id-map",
        type=str,
        default="data/faiss_id_map.json",
        help="Output ID map JSON path.",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: file not found: {input_path}")
        sys.exit(1)

    candidates = load_candidates(input_path)
    print(f"Loaded {len(candidates)} candidates.")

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

    store = FAISSStore(index_path=Path(args.index), id_map_path=Path(args.id_map))
    store.build(profiles)
    store.save()
    print(f"Index built with {len(profiles)} candidates.")
    print(f"Saved to {args.index} and {args.id_map}")


if __name__ == "__main__":
    main()
