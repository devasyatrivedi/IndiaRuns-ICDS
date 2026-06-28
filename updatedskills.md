# ICDS Engineering Skill

## Project Overview

This project is the Intelligent Candidate Discovery System (ICDS).

Goals:

- Maintain all existing functionality.
- Never break existing tests.
- Build features incrementally.
- Every sprint must end with green tests.
- Production quality only.
- No placeholder implementations.

---

# Development Philosophy

Before changing code:

1. Understand current architecture.
2. Read nearby files.
3. Follow existing patterns.
4. Extend instead of rewriting.
5. Preserve backwards compatibility.

Never:

- remove existing APIs
- rename public interfaces without updating callers
- break tests
- duplicate logic

---

# Sprint Workflow

For every sprint:

1. Read requirements.
2. Inspect existing implementation.
3. Create implementation plan.
4. Implement.
5. Run targeted tests.
6. Fix failures.
7. Run broader suite.
8. Commit mentally before next sprint.

Never start Sprint B before Sprint A passes.

---

# Testing Rules

After every logical change:

Run:

pytest tests/<affected>

If successful:

Run:

pytest

No sprint is complete until all tests pass.

---

# Code Quality

Always:

- type hints
- dataclasses where appropriate
- logging instead of print
- small functions
- descriptive names

Never:

- magic numbers
- duplicated parsing
- deeply nested code
- global mutable state

---

# Performance Rules

Prefer:

streaming

batching

vectorized operations

lazy loading

Avoid:

reading large files twice

recomputing embeddings

loading unnecessary objects

---

# Safety Rules

Never hallucinate candidate data.

Never fabricate reasoning.

Never invent missing fields.

Always use defaults.

---

# Ranking Rules

Submission format is sacred.

Columns:

candidate_id
rank
score
reasoning

Exactly 100 rows.

Score:

0–1

descending

Reasoning:

facts only

No internal scores.

---

# Coding Order

Always complete:

Implementation

↓

Unit tests

↓

Validation

↓

Refactoring

↓

Documentation

Never the opposite.

---

# When Unsure

Search the codebase before writing new code.

Prefer reuse over invention.

# architecture-agent

Responsibility:

Understand project structure
Find integration points
Prevent duplicate implementations
Suggest extension instead of replacement

Used before every sprint.

# 2. ingestion-agent

Owns:

icds/ingestion/

Responsibilities:

JSONL loading
parsing
schema handling
streaming
backward compatibility

# 3. indexing-agent

Owns:

FAISS
EmbeddingService
build_index.py

Responsibilities:

offline index creation
persistence
loading
query optimization

# 4. scoring-agent

Owns:

FeatureScorer
HybridScorer
HoneypotDetector

Responsibilities:

scoring algorithms
weighting
normalization
ranking logic

# 5. llm-agent

Owns:

LLMRanker
Prompt construction
Batch inference

Rules:

never process more than 200 candidates
CPU only
offline only

# 6. validation-agent

Owns:

validate_submission.py
submission_writer.py

Responsibilities:

CSV format
validator compliance
reasoning generation
score ordering

# 7. testing-agent

Responsibilities:

write tests
update tests
run affected tests
preserve previous behavior

Never changes production code.

# 8. performance-agent

Responsibilities:

profile bottlenecks
reduce memory
improve runtime
ensure <5 minute execution

Never change logic.

# 9. refactor-agent

Responsibilities:

cleanup only
no behavior changes
reduce duplication
improve readability

Must never run before tests pass.

# 10. release-agent

Final responsibilities:

run full pipeline
validate output
verify metadata
ensure submission is reproducible
~