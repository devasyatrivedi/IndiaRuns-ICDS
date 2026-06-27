# ICDS — Intelligent Candidate Discovery System
> Agent configuration for Claude Code. Read this file fully before touching any code.

---

## Problem Statement (verbatim — do not paraphrase or reframe)

Recruiters go through hundreds of profiles and still often miss the right person.
Not because the talent isn't there — but because keyword filters can't see what
actually matters. Build an AI system that ranks candidates the way a great recruiter
would — not by matching keywords, but by actually understanding who fits the role.

**What the system must do:**
1. Read a job description and actually understand what the role needs — not just pull out words.
2. Look at the full picture — career history, skills, behavioral signals, platform activity — and figure out who genuinely fits.
3. Deliver a shortlist that a recruiter can trust.

---

## All Architectural Decisions Are Final

Do not suggest alternatives. Do not ask about choices. Every decision below is locked.

| Decision | Choice | Reason it's final |
|---|---|---|
| LLM backbone | `google/flan-t5-base` (HuggingFace, local, offline) | No API key required |
| Vector DB | FAISS (`faiss-cpu`) — in-memory, persisted to disk | Fastest, zero infra |
| Dashboard UI | FastAPI + Jinja2 templates | No JS build step, no npm |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` | Locked |
| Structured DB | SQLite (dev) → PostgreSQL-compatible via SQLAlchemy | Locked |
| NLP | spaCy `en_core_web_sm` | Locked |
| Data validation | Pydantic v2 | Locked |
| API framework | FastAPI (async, Python 3.10+) | Locked |
| Test framework | pytest throughout, TDD order enforced | Locked |

---

## Project Layout

```
icds/
├── CLAUDE.md                  ← you are here
├── SKILL.md                   ← skill file, read before implementing any layer
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
│   ├── raw/                   # gitignored — candidates.csv lands here
│   ├── processed/             # gitignored — cleaned parquet/CSV
│   ├── faiss.index            # gitignored — persisted FAISS index
│   └── faiss_id_map.json      # gitignored — index position → candidate_id
│
├── icds/
│   ├── __init__.py
│   │
│   ├── ingestion/             # Sprint 1
│   │   ├── downloader.py      # gdown → data/raw/candidates.csv
│   │   ├── cleaner.py         # Pandas pipeline
│   │   ├── models.py          # Pydantic CandidateProfile
│   │   └── db.py              # SQLAlchemy models + engine
│   │
│   ├── embeddings/            # Sprint 2
│   │   ├── embedding_service.py   # SentenceTransformer wrapper
│   │   └── faiss_store.py         # build / load / query FAISS index
│   │
│   ├── ranking/               # Sprint 3
│   │   ├── llm_ranker.py      # flan-t5-base pipeline + prompt
│   │   └── prompts.py         # prompt templates (constants only)
│   │
│   ├── scoring/               # Sprint 4
│   │   └── hybrid_scorer.py   # weighted blend → 0-100 + explanation
│   │
│   ├── api/                   # Sprint 5
│   │   ├── main.py            # FastAPI app + lifespan
│   │   └── routes.py          # GET /, POST /search, POST /shortlist, GET /shortlist
│   │
│   ├── feedback/              # Sprint 6
│   │   ├── feedback_store.py  # SQLAlchemy feedback table
│   │   └── reranker.py        # penalty multiplier logic
│   │
│   └── templates/             # Sprint 5
│       ├── base.html
│       ├── index.html
│       ├── results.html
│       └── shortlist.html
│
└── tests/
    ├── test_ingestion.py      # Sprint 1
    ├── test_embeddings.py     # Sprint 2
    ├── test_ranking.py        # Sprint 3
    ├── test_scoring.py        # Sprint 4
    ├── test_api.py            # Sprint 5
    └── test_feedback.py       # Sprint 6
```

---

## Dataset

- **Source:** `https://drive.google.com/uc?export=download&id=1MfD47XvVdRKBGRAyzGOxDCEf2ve96Jjo`
- **Landing path:** `data/raw/candidates.csv`
- **Sprint 1 action:** Download → inspect schema → print column names, dtypes, null%, 3 sample values per column → derive Pydantic model fields from actual columns. Never hardcode assumed column names.

---

## Sprint Status (update as you complete each sprint)

| Sprint | Title | Story | Status |
|---|---|---|---|
| 1 | Data Foundation | "I can ingest and clean candidate CSVs" | ☐ TODO |
| 2 | Embedding Engine | "Semantic search over keyword filters" | ☐ TODO |
| 3 | LLM Ranking Core | "Intelligent fit scores with reasoning" | ☐ TODO |
| 4 | Hybrid Scorer | "All signals, one trusted score" | ☐ TODO |
| 5 | API + Dashboard | "Web UI to discover and shortlist" | ☐ TODO |
| 6 | Feedback Loop | "Rankings improve with recruiter input" | ☐ TODO |

---

## Key Commands

```bash
# First-time setup
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm

# Run all tests (must be green before closing any sprint)
pytest tests/ -v

# Run a single sprint's tests
pytest tests/test_ingestion.py -v

# Start the web app (Sprint 5+)
uvicorn icds.api.main:app --reload --port 8000

# Download dataset (Sprint 1)
python -c "from icds.ingestion.downloader import download_dataset; download_dataset()"
```

---

## Coding Conventions — Enforce Without Exception

### TDD (Test-Driven Development)
- Write the test → run it → watch it fail → implement → make it green.
- Never write implementation before the test exists.
- Every function that does real work has at least one pytest test.

### SQLAlchemy ORM Only
- Zero raw SQL strings anywhere in the codebase.
- All DB interaction through SQLAlchemy ORM session + models.
- Schema must be compatible with PostgreSQL (use `String`, `Integer`, `Float`, `DateTime`, `Text` — no SQLite-only types).

### Pydantic v2 for All Data Models
- `CandidateProfile` is the canonical data contract throughout.
- Use `model_validator` for cross-field validation.
- Never pass raw dicts between layers — always deserialize into Pydantic models first.

### Column Names Are Runtime-Discovered
- Sprint 1 inspects the CSV and reports actual column names.
- All subsequent code maps to those names via a `COLUMN_MAP` dict in `icds/ingestion/cleaner.py`.
- Updating `COLUMN_MAP` is the single change needed if the dataset schema changes.

### No External Calls in Tests
- Embedding model, LLM, and FAISS calls must be mockable.
- Use `pytest.fixture` + `monkeypatch` or `unittest.mock.patch` for Sprint 3+ tests.
- Tests must pass offline (no internet required after dataset download).

### Jinja2 Dashboard Rules
- No JavaScript frameworks, no npm, no CDN CSS frameworks.
- Inline `<style>` only — keep it minimal.
- Two primary pages: job description input form + ranked results table.
- Every result row shows: rank, candidate name/ID, hybrid score (0-100), explanation line.

### Simple Design (XP)
- No class until two functions need shared state.
- No abstraction until the same logic appears in three places.
- No "just in case" parameters or config knobs — build what the sprint story needs.

---

## Hybrid Scoring Formula (Sprint 4)

```
hybrid_score = (
    cosine_similarity_score * 0.40 +
    llm_fit_score_normalized * 0.40 +
    behavioral_signal_score  * 0.20
) * 100
```

- All three inputs normalized to [0, 1] before blending.
- `cosine_similarity_score`: FAISS cosine distance converted to similarity.
- `llm_fit_score_normalized`: raw LLM integer (0–10) divided by 10.
- `behavioral_signal_score`: derived from whichever behavioral/platform columns exist in the real dataset (endorsements, profile completeness, response rate, etc.). Document which columns are used.
- Output: float in [0, 100], rounded to 1 decimal.

Explanation line format:
```
f"Semantic: {cos:.0%} | LLM fit: {llm}/10 | Signals: {sig:.0%}"
```

---

## LLM Ranker Prompt Template (Sprint 3)

```
You are an expert recruiter. Given the job description and the candidate profile
below, rate the candidate's fit on a scale of 0 to 10. Think step by step.

Job Description:
{jd}

Candidate Profile:
{profile}

Rating (0-10):
```

- Parse integer from generated text with `re.search(r'\b([0-9]|10)\b', output)`.
- Fallback to `5` if parsing fails — log a warning, never raise.
- Batch all candidates before UI blocking — use `tqdm` progress bar.

---

## FAISS Index Conventions (Sprint 2)

- Index type: `faiss.IndexFlatIP` (inner product on L2-normalised vectors = cosine similarity).
- Normalise all vectors with `faiss.normalize_L2(vectors)` before `add()`.
- Persist: `faiss.write_index(index, "data/faiss.index")`.
- ID map: `json.dump(id_map, open("data/faiss_id_map.json", "w"))` — maps int position → `candidate_id` string.
- Query returns top-50 neighbours; hybrid scorer reduces to top-10.

---

## Feedback & Re-ranking (Sprint 6)

- Feedback table columns: `id, session_id, candidate_id, jd_hash, feedback (+1/-1), created_at`.
- `jd_hash` = `hashlib.md5(jd_text.encode()).hexdigest()[:12]`.
- Re-ranking rule: if a candidate has ≥ 1 negative feedback for the same `jd_hash`, multiply their `hybrid_score` by **0.85** before final sort.
- Metrics endpoint `GET /metrics` returns JSON: `{total_searches, avg_top1_score, shortlist_rate, positive_feedback, negative_feedback}`.

---

## Hard Constraints — Never Violate

1. Python 3.10+ only.
2. `faiss-cpu` — not `faiss-gpu`. No CUDA dependency.
3. No API keys anywhere. `flan-t5-base` runs fully local.
4. All dependencies pinned in `requirements.txt` with `==` versions.
5. `data/` directory entirely in `.gitignore`.
6. SQLAlchemy ORM — zero raw SQL strings.
7. Jinja2 templates — zero React, Vue, Angular, npm.
8. spaCy model `en_core_web_sm` — downloaded via setup step, not committed to repo.
9. All sprint tests must be green before proceeding to the next sprint.
10. Column names derived from real CSV at runtime — never assumed or hardcoded.

---

## Read Next

Before implementing any layer, read `SKILL.md` in this project root.
It contains the step-by-step implementation playbook for each sprint,
including the exact TDD sequence, edge cases to handle, and output contracts.
