# ICDS — Intelligent Candidate Discovery System

Recruiters go through hundreds of profiles and still often miss the right person. Not because the talent isn't there — but because keyword filters can't see what actually matters.

ICDS ranks candidates the way a great recruiter would: not by matching keywords, but by actually understanding who fits the role.

---

## How It Works

A job description goes in. A trusted shortlist comes out.

Under the hood, three signals are blended into one score:

| Signal | Weight | Source |
|---|---|---|
| Semantic similarity | 40% | FAISS cosine search over candidate embeddings |
| LLM fit score | 40% | `flan-t5-base` rates candidate fit 0–10 |
| Behavioral signals | 20% | Endorsements, profile completeness, GitHub activity |

```
hybrid_score = (cosine × 0.40 + llm_fit × 0.40 + signals × 0.20) × 100
```

Every result shows an explanation line: `Semantic: 87% | LLM fit: 8/10 | Signals: 72%`

Recruiters can shortlist candidates and give thumbs up/down feedback. Negatively-rated candidates are down-weighted on future searches for the same role.

---

## Stack

Everything runs locally. No API keys. No npm. No cloud dependency.

| Layer | Choice |
|---|---|
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector search | FAISS `IndexFlatIP` (cosine, persisted to disk) |
| LLM ranker | `google/flan-t5-base` via HuggingFace Transformers |
| NLP | spaCy `en_core_web_sm` |
| Data validation | Pydantic v2 |
| Database | SQLite via SQLAlchemy ORM (PostgreSQL-compatible schema) |
| Web UI | FastAPI + Jinja2 templates |
| Tests | pytest (65 tests, TDD throughout) |

---

## Setup

**Requirements:** Python 3.10+

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download the spaCy model
python -m spacy download en_core_web_sm

# 4. Download the candidate dataset
python -c "from icds.ingestion.downloader import download_dataset; download_dataset()"
```

The dataset lands at `data/raw/candidates.csv` (gitignored).

---

## Running the App

```bash
uvicorn icds.api.main:app --reload --port 8000
```

Open `http://localhost:8000` — paste a job description, hit Search, shortlist candidates.

### API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Job description input form |
| `POST` | `/search` | Run the full pipeline, return ranked results |
| `POST` | `/shortlist/{candidate_id}` | Add a candidate to the shortlist |
| `GET` | `/shortlist` | View shortlisted candidates |
| `POST` | `/feedback/{candidate_id}` | Record +1 / -1 recruiter feedback |
| `GET` | `/metrics` | Usage and feedback statistics |

---

## Ranked Output CSV

Generate a submission-ready ranked candidate file from the command line:

```bash
# Basic — reads JD from file, writes top-10 to output/ranked_candidates.csv
python run_pipeline.py --jd jd_input.txt

# Custom shortlist size and output path
python run_pipeline.py --jd jd_input.txt --top-n 20 --output output/shortlist.csv

# Paste JD inline without a file
python run_pipeline.py --jd-text "Senior Python engineer with 5 years ML experience"

# Rename columns to match a specific submission format
python run_pipeline.py --jd jd_input.txt \
  --remap "candidate_name=Full Name,hybrid_score=Match Score"

# Force re-download or re-index (skip cache)
python run_pipeline.py --jd jd_input.txt --force-download --force-reindex
```

### Output columns

| Column | Example |
|---|---|
| `rank` | `1` |
| `candidate_id` | `CAND_042` |
| `candidate_name` | `Priya Sharma` |
| `current_title` | `Senior Data Scientist` |
| `years_of_experience` | `6.5` |
| `key_skills` | `Python; ML; SQL; TensorFlow; Pandas` |
| `hybrid_score` | `83.4` |
| `semantic_score_pct` | `87.0%` |
| `llm_fit_score` | `8/10` |
| `signal_score_pct` | `72.0%` |
| `recommendation_tier` | `Highly Recommended` |
| `reasoning` | `Semantic: 87% | LLM fit: 8/10 | Signals: 72%` |

### Recommendation tiers

| Score | Tier |
|---|---|
| ≥ 80 | Highly Recommended |
| ≥ 60 | Recommended |
| ≥ 40 | Consider |
| < 40 | Not Recommended |

Output is written to `output/` (gitignored). The `--remap` flag accepts comma-separated `KEY=VALUE` pairs and renames only the specified columns — all others stay unchanged.

---

## Running Tests

```bash
# All 65 tests
pytest tests/ -v

# Individual sprints
pytest tests/test_ingestion.py -v
pytest tests/test_embeddings.py -v
pytest tests/test_ranking.py -v
pytest tests/test_scoring.py -v
pytest tests/test_api.py -v
pytest tests/test_feedback.py -v
pytest tests/test_output.py -v
```

All tests run offline after the dataset is downloaded. ML models are mocked in tests — no GPU required.

---

## Project Structure

```
icds/
├── ingestion/        # CSV download, cleaning, Pydantic models, SQLAlchemy DB
├── embeddings/       # SentenceTransformer wrapper + FAISS index build/query
├── ranking/          # flan-t5-base LLM ranker + prompt templates
├── scoring/          # Hybrid scorer: blends all three signals into 0–100
├── output/           # CSV exporter + ranked output writer
├── api/              # FastAPI app, route handlers, lifespan
├── feedback/         # Feedback storage + score penalty re-ranker
└── templates/        # Jinja2 HTML (index, results, shortlist)
tests/                # One test file per sprint
data/                 # gitignored — raw CSV, FAISS index, processed files
output/               # gitignored — ranked_candidates.csv lands here
run_pipeline.py       # CLI entry point for end-to-end pipeline + CSV export
jd_input.txt          # Sample job description for testing
```

---

## Feedback & Re-ranking

Recruiter feedback is stored per candidate per job description (hashed). If a candidate receives any negative feedback (`-1`) for the same role, their hybrid score is multiplied by **0.85** before the final sort — surfacing better fits over time without retraining.

`GET /metrics` returns live stats: total searches, shortlist rate, positive and negative feedback counts.
