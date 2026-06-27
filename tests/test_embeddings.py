"""Sprint 2 — Embedding Engine tests (TDD: written before implementation)."""
import json
import numpy as np
import pytest

from icds.ingestion.models import CandidateProfile


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def svc():
    from icds.embeddings.embedding_service import EmbeddingService
    return EmbeddingService()


@pytest.fixture
def sample_candidates() -> list[CandidateProfile]:
    return [
        CandidateProfile(
            candidate_id=f"CAND_000000{i}",
            name=f"Candidate {i}",
            current_title=title,
            about=about,
            skills_list=skills,
        )
        for i, (title, about, skills) in enumerate([
            ("Machine Learning Engineer", "Deep learning, PyTorch, model deployment", ["pytorch", "python", "ml"]),
            ("Data Engineer", "Building pipelines with Spark and Airflow", ["spark", "airflow", "sql"]),
            ("Backend Engineer", "REST APIs, microservices, Python", ["python", "fastapi", "docker"]),
            ("Frontend Developer", "React, TypeScript, CSS", ["react", "typescript", "css"]),
            ("DevOps Engineer", "Kubernetes, CI/CD, infrastructure", ["kubernetes", "terraform", "jenkins"]),
        ])
    ]


# ---------------------------------------------------------------------------
# EmbeddingService tests
# ---------------------------------------------------------------------------

def test_embed_returns_correct_shape(svc):
    vec = svc.embed("Python developer with 5 years experience")
    assert vec.shape == (384,), f"Expected (384,), got {vec.shape}"


def test_embed_is_normalised(svc):
    vec = svc.embed("any text")
    assert abs(np.linalg.norm(vec) - 1.0) < 1e-5, "Vector must be L2-normalised"


def test_similar_texts_have_high_cosine(svc):
    a = svc.embed("senior Python developer Django REST")
    b = svc.embed("Python backend engineer Django REST API")
    similarity = float(np.dot(a, b))
    assert similarity > 0.80, f"Expected > 0.80, got {similarity:.4f}"


def test_embed_batch_shape(svc):
    texts = ["Python dev", "Java engineer", "ML researcher"]
    vecs = svc.embed_batch(texts)
    assert vecs.shape == (3, 384)
    for vec in vecs:
        assert abs(np.linalg.norm(vec) - 1.0) < 1e-5


# ---------------------------------------------------------------------------
# FAISSStore tests
# ---------------------------------------------------------------------------

def test_faiss_build_and_query(tmp_path, sample_candidates):
    from icds.embeddings.faiss_store import FAISSStore
    store = FAISSStore(
        index_path=tmp_path / "faiss.index",
        id_map_path=tmp_path / "faiss_id_map.json",
    )
    store.build(sample_candidates)
    results = store.query("machine learning engineer", k=3)
    assert len(results) == 3
    assert all("candidate_id" in r for r in results)
    assert all("score" in r for r in results)


def test_faiss_persist_and_reload(tmp_path, sample_candidates):
    from icds.embeddings.faiss_store import FAISSStore
    store = FAISSStore(
        index_path=tmp_path / "faiss.index",
        id_map_path=tmp_path / "faiss_id_map.json",
    )
    store.build(sample_candidates)
    store.save()

    store2 = FAISSStore(
        index_path=tmp_path / "faiss.index",
        id_map_path=tmp_path / "faiss_id_map.json",
    )
    store2.load()
    results = store2.query("data engineer", k=2)
    assert len(results) == 2


def test_faiss_query_returns_fewer_than_k_when_small(tmp_path):
    from icds.embeddings.faiss_store import FAISSStore
    candidates = [
        CandidateProfile(candidate_id="CAND_0000001", name="Alice", current_title="Python dev", skills_list=["python"]),
    ]
    store = FAISSStore(
        index_path=tmp_path / "faiss.index",
        id_map_path=tmp_path / "faiss_id_map.json",
    )
    store.build(candidates)
    results = store.query("Python developer", k=10)
    assert len(results) == 1  # only 1 candidate indexed
