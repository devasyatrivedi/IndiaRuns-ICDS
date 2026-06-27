---
name: icds-builder
description: >
  Step-by-step implementation skill for the Intelligent Candidate Discovery System (ICDS).
  Trigger this skill whenever working on any component of ICDS — ingestion, embeddings,
  LLM ranking, hybrid scoring, FastAPI routes, Jinja2 templates, or the feedback loop.
  Also trigger when writing pytest tests for any ICDS module, debugging FAISS index issues,
  tuning the hybrid scorer weights, or wiring up the flan-t5-base ranker.
  Contains the exact TDD sequence, output contracts, and edge-case handling for all 6 sprints.
---

# ICDS Builder Skill

Implementation playbook for the Intelligent Candidate Discovery System.
This skill governs how every sprint's code is written — sequence, contracts, edge cases, tests first.

---

## Before Writing Any Code

1. Re-read `CLAUDE.md` to confirm which sprint you're on and what columns were discovered in Sprint 1.
2. Check `tests/` for any existing test in scope — never re-implement a passing test's logic.
3. Confirm the sprint's user story is the only scope. Do not build ahead.

---

## Sprint 1 — Data Foundation

**Story:** "I can ingest and clean candidate CSVs."

### TDD sequence (write tests in this order)

```python
# tests/test_ingestion.py

def test_csv_downloads_to_expected_path():
    # after download_dataset(), data/raw/candidates.csv must exist and be > 0 bytes

def test_schema_inspector_prints_all_columns():
    # inspect_schema() returns a dict with keys: column_names, dtypes, null_pct, samples

def test_cleaning_is_idempotent(raw_df):
    # clean(clean(df)) == clean(df) — running cleaner twice produces same result

def test_pydantic_model_rejects_missing_required_field():
    # CandidateProfile(**{}) raises ValidationError

def test_pydantic_model_accepts_valid_row(sample_row):
    # CandidateProfile(**sample_row) succeeds, years_of_experience is float

def test_db_ingest_row_count_matches_cleaned_df(session, cleaned_df):
    # after ingest_to_db(cleaned_df, session), session.query(Candidate).count() == len(cleaned_df)
```

### Implementation order (after each test is written and failing)

1. `icds/ingestion/downloader.py`
   - `download_dataset(dest="data/raw/candidates.csv") -> Path`
   - Use `requests.get(GDRIVE_EXPORT_URL, stream=True)` — gdown is preferred but requests is fallback
   - GDRIVE_EXPORT_URL = `"https://drive.google.com/uc?export=download&id=1MfD47XvVdRKBGRAyzGOxDCEf2ve96Jjo"`

2. `icds/ingestion/cleaner.py`
   - `inspect_schema(path) -> dict` — print and return column names, dtypes, null%, 3 sample values
   - `COLUMN_MAP: dict` — populated after schema inspection, maps semantic names to actual CSV columns
   - `clean(df: pd.DataFrame) -> pd.DataFrame`
     - Strip whitespace from all string columns
     - Normalize casing (lowercase skills/title fields)
     - Parse tenure/date columns → `years_of_experience: float` (use `pd.to_datetime` + delta in years)
     - Fill numeric nulls with `0.0`; fill string nulls with `""`
     - Extract skills list: `df["skills_list"] = df[COLUMN_MAP["skills"]].str.split(r"[,;|]")`

3. `icds/ingestion/models.py` (Pydantic)
   ```python
   class CandidateProfile(BaseModel):
       candidate_id: str
       name: str
       skills_list: list[str] = []
       years_of_experience: float = 0.0
       current_title: str = ""
       about: str = ""
       # behavioral signals — add fields discovered from real CSV
       
       @model_validator(mode="before")
       @classmethod
       def coerce_skills(cls, v):
           # ensure skills_list is always a list, never a bare string
   ```

4. `icds/ingestion/db.py` (SQLAlchemy)
   ```python
   Base = declarative_base()

   class Candidate(Base):
       __tablename__ = "candidates"
       candidate_id = Column(String, primary_key=True)
       name = Column(String)
       skills_json = Column(Text)        # json.dumps(skills_list)
       years_of_experience = Column(Float)
       current_title = Column(String)
       about = Column(Text)
       shortlisted = Column(Integer, default=0)
       created_at = Column(DateTime, default=datetime.utcnow)

   def get_engine(db_url="sqlite:///data/icds.db"):
       return create_engine(db_url)

   def ingest_to_db(cleaned_df, session):
       # upsert rows — use session.merge() on primary key
   ```

### Output contract leaving Sprint 1
- `data/raw/candidates.csv` exists
- `data/icds.db` exists with a populated `candidates` table
- `icds/ingestion/cleaner.py` exports `COLUMN_MAP` used by all downstream modules
- All 6 tests green

---

## Sprint 2 — Embedding Engine

**Story:** "Semantic search beats keyword filters."

### TDD sequence

```python
# tests/test_embeddings.py

def test_embed_returns_correct_shape():
    svc = EmbeddingService()
    vec = svc.embed("Python developer with 5 years experience")
    assert vec.shape == (384,)   # all-MiniLM-L6-v2 output dim

def test_embed_is_normalised():
    svc = EmbeddingService()
    vec = svc.embed("any text")
    assert abs(np.linalg.norm(vec) - 1.0) < 1e-5

def test_faiss_build_and_query(tmp_path, sample_candidates):
    store = FAISSStore()
    store.build(sample_candidates)          # list[CandidateProfile]
    results = store.query("machine learning engineer", k=3)
    assert len(results) == 3
    assert all("candidate_id" in r for r in results)

def test_faiss_persist_and_reload(tmp_path, sample_candidates):
    store = FAISSStore(index_path=tmp_path/"faiss.index",
                       id_map_path=tmp_path/"faiss_id_map.json")
    store.build(sample_candidates)
    store.save()
    store2 = FAISSStore(index_path=tmp_path/"faiss.index",
                        id_map_path=tmp_path/"faiss_id_map.json")
    store2.load()
    results = store2.query("data engineer", k=2)
    assert len(results) == 2

def test_similar_texts_have_high_cosine(svc):
    a = svc.embed("senior Python developer Django REST")
    b = svc.embed("Python backend engineer Django REST API")
    assert float(np.dot(a, b)) > 0.80
```

### Implementation order

1. `icds/embeddings/embedding_service.py`
   ```python
   class EmbeddingService:
       MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
       
       def __init__(self):
           self._model = SentenceTransformer(self.MODEL_NAME)
       
       def embed(self, text: str) -> np.ndarray:
           vec = self._model.encode([text], normalize_embeddings=True)[0]
           return vec.astype("float32")
       
       def embed_batch(self, texts: list[str]) -> np.ndarray:
           return self._model.encode(texts, normalize_embeddings=True,
                                     show_progress_bar=True).astype("float32")
   ```

2. `icds/embeddings/faiss_store.py`
   - Candidate text representation = `f"{profile.name} {profile.current_title} {' '.join(profile.skills_list)} {profile.about}"`
   - Index type: `faiss.IndexFlatIP` (inner product on normalised vectors = cosine)
   - `build(candidates)` → encode all → `faiss.normalize_L2` → `index.add` → store int→id map
   - `query(jd_text, k=50) -> list[dict]` → returns `[{candidate_id, score}, ...]`
   - `save()` / `load()` — `faiss.write_index` + `json.dump`

### Output contract leaving Sprint 2
- `data/faiss.index` and `data/faiss_id_map.json` exist after `store.save()`
- `store.query(jd, k=50)` returns 50 `{candidate_id, score}` dicts sorted by descending score
- All 5 tests green

---

## Sprint 3 — LLM Ranking Core

**Story:** "Intelligent fit scores with reasoning."

### TDD sequence (mock the HuggingFace pipeline)

```python
# tests/test_ranking.py

@pytest.fixture
def mock_pipeline(monkeypatch):
    def fake_pipe(prompt, max_new_tokens, **kw):
        return [{"generated_text": "The candidate scores 7 out of 10."}]
    monkeypatch.setattr("icds.ranking.llm_ranker.pipeline", lambda *a, **kw: fake_pipe)

def test_ranker_returns_int_in_range(mock_pipeline):
    ranker = LLMRanker()
    score = ranker.score_one("Python dev job", "5 years Python, Django")
    assert 0 <= score <= 10

def test_ranker_handles_malformed_output(mock_pipeline, monkeypatch):
    # patch pipeline to return "The candidate is a good fit."  (no digit)
    # score must fall back to 5
    ...

def test_batch_returns_same_length(mock_pipeline):
    ranker = LLMRanker()
    profiles = [f"Candidate {i}" for i in range(5)]
    scores = ranker.score_batch("Python dev job", profiles)
    assert len(scores) == 5

def test_score_is_parsed_from_first_digit_found(mock_pipeline, monkeypatch):
    # output: "Rating: 8\nSome explanation"
    # must parse 8, not any digit from explanation
    ...
```

### Implementation order

1. `icds/ranking/prompts.py`
   ```python
   RANKER_PROMPT = (
       "You are an expert recruiter. Given the job description and the candidate "
       "profile below, rate the candidate's fit on a scale of 0 to 10. "
       "Think step by step.\n\n"
       "Job Description:\n{jd}\n\n"
       "Candidate Profile:\n{profile}\n\n"
       "Rating (0-10):"
   )
   ```

2. `icds/ranking/llm_ranker.py`
   ```python
   class LLMRanker:
       MODEL_NAME = "google/flan-t5-base"
       _DIGIT_RE = re.compile(r'\b(10|[0-9])\b')
       
       def __init__(self):
           self._pipe = pipeline("text2text-generation", model=self.MODEL_NAME)
       
       def _parse_score(self, text: str) -> int:
           m = self._DIGIT_RE.search(text)
           if not m:
               logger.warning("Could not parse score from: %r — defaulting to 5", text)
               return 5
           return int(m.group(1))
       
       def score_one(self, jd: str, profile_text: str) -> int:
           prompt = RANKER_PROMPT.format(jd=jd, profile=profile_text)
           out = self._pipe(prompt, max_new_tokens=32)[0]["generated_text"]
           return self._parse_score(out)
       
       def score_batch(self, jd: str, profile_texts: list[str]) -> list[int]:
           return [self.score_one(jd, p) for p in tqdm(profile_texts, desc="LLM ranking")]
   ```

### Output contract leaving Sprint 3
- `ranker.score_batch(jd, profiles)` returns `list[int]` in `[0, 10]`, same length as input
- Malformed outputs silently default to `5` with a log warning, never raise
- All 4 tests green with mocked pipeline

---

## Sprint 4 — Hybrid Scorer

**Story:** "All signals, one trusted score."

### TDD sequence

```python
# tests/test_scoring.py

def test_all_scores_in_range(sample_scored_candidates):
    scorer = HybridScorer()
    results = scorer.rank(sample_scored_candidates, top_n=5)
    assert all(0 <= r["hybrid_score"] <= 100 for r in results)

def test_ranking_is_monotone_descending(sample_scored_candidates):
    scorer = HybridScorer()
    results = scorer.rank(sample_scored_candidates, top_n=5)
    scores = [r["hybrid_score"] for r in results]
    assert scores == sorted(scores, reverse=True)

def test_top_n_respected(sample_scored_candidates):
    scorer = HybridScorer()
    results = scorer.rank(sample_scored_candidates, top_n=3)
    assert len(results) == 3

def test_explanation_line_present(sample_scored_candidates):
    scorer = HybridScorer()
    results = scorer.rank(sample_scored_candidates, top_n=1)
    assert "Semantic" in results[0]["explanation_line"]
    assert "LLM fit" in results[0]["explanation_line"]
    assert "Signals" in results[0]["explanation_line"]

def test_normalisation_handles_zero_division():
    # all behavioral scores are 0 — must not raise ZeroDivisionError
    scorer = HybridScorer()
    results = scorer.rank([...zero_signal_candidates...], top_n=1)
    assert results[0]["hybrid_score"] >= 0
```

### Implementation

```python
# icds/scoring/hybrid_scorer.py

class HybridScorer:
    WEIGHTS = {"cosine": 0.40, "llm": 0.40, "signal": 0.20}

    def rank(
        self,
        candidates: list[dict],   # each has: candidate_id, name, cosine_score, llm_score, signal_score
        top_n: int = 10,
    ) -> list[dict]:
        scored = []
        for c in candidates:
            cos  = self._norm(c["cosine_score"], 0.0, 1.0)
            llm  = self._norm(c["llm_score"],    0,   10)
            sig  = self._norm(c["signal_score"],
                              min(x["signal_score"] for x in candidates),
                              max(x["signal_score"] for x in candidates))
            hybrid = (
                cos * self.WEIGHTS["cosine"] +
                llm * self.WEIGHTS["llm"]    +
                sig * self.WEIGHTS["signal"]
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
    def _norm(value, lo, hi) -> float:
        if hi == lo:
            return 0.0
        return max(0.0, min(1.0, (value - lo) / (hi - lo)))
```

### Signal score derivation
- After Sprint 1, document which columns became `signal_score` here.
- Typical formula: `signal_score = endorsements_count + (profile_completeness_pct / 10)`
- If no behavioral columns exist in the CSV, set `signal_score = 0.0` for all and log a warning.

### Output contract leaving Sprint 4
- `scorer.rank(candidates, top_n=N)` returns exactly N dicts (or fewer if input < N)
- All `hybrid_score` values in [0, 100]
- All 5 tests green

---

## Sprint 5 — FastAPI + Jinja2 Dashboard

**Story:** "Web UI to discover and shortlist."

### TDD sequence (FastAPI TestClient)

```python
# tests/test_api.py

@pytest.fixture
def client():
    from icds.api.main import app
    return TestClient(app)

def test_home_page_returns_200(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert "<textarea" in resp.text

def test_search_returns_results(client, monkeypatch):
    # monkeypatch the full pipeline to return 2 fake candidates
    ...
    resp = client.post("/search", data={"jd_text": "Python developer"})
    assert resp.status_code == 200
    assert "hybrid_score" in resp.text or "Rank" in resp.text

def test_shortlist_marks_candidate_in_db(client, session):
    resp = client.post("/shortlist/cand_001")
    assert resp.status_code in (200, 302)
    cand = session.get(Candidate, "cand_001")
    assert cand.shortlisted == 1

def test_shortlist_page_shows_shortlisted_candidates(client):
    resp = client.get("/shortlist")
    assert resp.status_code == 200
```

### Route map

| Method | Path | Action |
|---|---|---|
| GET | `/` | Render `index.html` — JD textarea + submit button |
| POST | `/search` | Full pipeline: embed JD → FAISS top-50 → LLM rank → hybrid score → top-10 → render `results.html` |
| POST | `/shortlist/{candidate_id}` | Set `candidates.shortlisted = 1` in DB, redirect to `/shortlist` |
| GET | `/shortlist` | Query DB for shortlisted candidates, render `shortlist.html` |

### `results.html` required columns
`Rank | Name | Hybrid Score | Explanation | Shortlist`

### Output contract leaving Sprint 5
- `uvicorn icds.api.main:app --reload` starts cleanly
- Full pipeline runs end-to-end on a real JD input
- All 4 tests green

---

## Sprint 6 — Feedback Loop

**Story:** "Rankings improve with recruiter input."

### TDD sequence

```python
# tests/test_feedback.py

def test_feedback_is_stored(session):
    store = FeedbackStore(session)
    store.record(session_id="s1", candidate_id="c1", jd_hash="abc123", feedback=1)
    assert session.query(Feedback).count() == 1

def test_negative_feedback_applies_penalty():
    reranker = Reranker()
    candidates = [{"candidate_id": "c1", "hybrid_score": 80.0},
                  {"candidate_id": "c2", "hybrid_score": 75.0}]
    neg_history = {"c1"}                        # c1 has prior negative feedback
    result = reranker.apply(candidates, neg_history)
    assert result[0]["candidate_id"] == "c2"    # c2 now ranks higher after penalty

def test_penalty_multiplier_is_0_85():
    reranker = Reranker()
    result = reranker.apply([{"candidate_id": "c1", "hybrid_score": 100.0}], {"c1"})
    assert abs(result[0]["hybrid_score"] - 85.0) < 0.01

def test_metrics_endpoint_returns_json(client):
    resp = client.get("/metrics")
    assert resp.status_code == 200
    data = resp.json()
    assert "total_searches" in data
    assert "shortlist_rate" in data

def test_e2e_penalty_lowers_rank(client, monkeypatch):
    # post search → shortlist → negative feedback → rerun same JD
    # assert penalised candidate rank is lower in second search
    ...
```

### Feedback table schema

```python
class Feedback(Base):
    __tablename__ = "feedback"
    id          = Column(Integer, primary_key=True, autoincrement=True)
    session_id  = Column(String)
    candidate_id= Column(String)
    jd_hash     = Column(String(12))
    feedback    = Column(Integer)   # +1 or -1
    created_at  = Column(DateTime, default=datetime.utcnow)
```

### JD hash
```python
import hashlib
def jd_hash(jd_text: str) -> str:
    return hashlib.md5(jd_text.encode()).hexdigest()[:12]
```

### Re-ranking rule
```python
PENALTY = 0.85

def apply(candidates, neg_history: set[str]) -> list[dict]:
    for c in candidates:
        if c["candidate_id"] in neg_history:
            c["hybrid_score"] = round(c["hybrid_score"] * PENALTY, 1)
    return sorted(candidates, key=lambda x: x["hybrid_score"], reverse=True)
```

### Output contract leaving Sprint 6
- `GET /metrics` returns valid JSON
- E2E test: negative-feedback candidate ranks lower on repeat search
- All 5 tests green

---

## Cross-Sprint Edge Cases

| Situation | Required behaviour |
|---|---|
| CSV column names differ from expected | Read from `COLUMN_MAP` — never raise, log warning and skip |
| LLM produces no digit in output | Default score = 5, log `WARNING`, never raise |
| FAISS query returns fewer than k results | Return however many exist, don't pad |
| All behavioral signal values are identical | `_norm` returns 0.0 for all — no ZeroDivisionError |
| Candidate has empty `about` field | Use `""` — embedding still works |
| Dataset has duplicate `candidate_id` | Use `session.merge()` — last write wins |
| JD textarea submitted empty | Return 400 with "Please enter a job description." in body |

---

## requirements.txt Template

```txt
# Data
pandas==2.2.2
numpy==1.26.4

# NLP / AI
spacy==3.7.4
sentence-transformers==3.1.1
transformers==4.44.2
torch==2.4.1          # CPU build — no CUDA
faiss-cpu==1.8.0
tqdm==4.66.5

# Data validation
pydantic==2.8.2

# Database
sqlalchemy==2.0.35

# Web
fastapi==0.115.0
uvicorn==0.30.6
jinja2==3.1.4
python-multipart==0.0.12

# Testing
pytest==8.3.3
httpx==0.27.2          # FastAPI TestClient dependency

# Dataset download
requests==2.32.3
gdown==5.2.0
```

Pin all versions with `==`. Run `pip freeze > requirements.txt` after confirming tests pass.

---

## Done Definition (per sprint)

A sprint is done when:
1. All tests for that sprint's module are green (`pytest tests/test_<module>.py -v`)
2. No test in a previous sprint has been broken
3. The user story is demonstrable (not just passing tests)
4. No TODOs in sprint scope remain in code
