"""Feature scorer for the ranking pipeline.

Computes a 0–1 feature score based on:
- Skill match against JD-required skills
- Years of experience (optimal range 5–9 years)
- Behavioral signals (response rate, open_to_work, etc.)
"""

import logging

logger = logging.getLogger(__name__)

# Broad set of skill keywords relevant to the Senior AI Engineer JD.
# Covers: embeddings/retrieval, vector DBs, Python/ML, ranking/evaluation,
# LLMs/GenAI, MLOps, data engineering, distributed systems.
JD_SKILL_KEYWORDS: set[str] = {
    # Embeddings / retrieval
    "embeddings",
    "retrieval",
    "information retrieval",
    "vector search",
    "semantic search",
    "sentence transformers",
    "bm25",
    "hybrid search",
    # Vector DBs
    "faiss",
    "pinecone",
    "milvus",
    "qdrant",
    "weaviate",
    "elasticsearch",
    "opensearch",
    "vector database",
    # Python / ML frameworks
    "python",
    "pytorch",
    "tensorflow",
    "jax",
    "scikit-learn",
    "sklearn",
    "pandas",
    "numpy",
    # Ranking / evaluation
    "ranking",
    "recommendation",
    "recommendation systems",
    "learning to rank",
    "ltr",
    "evaluation",
    "ndcg",
    "mrr",
    "map",
    "auc",
    "ab test",
    "a/b testing",
    "offline evaluation",
    "online evaluation",
    "mab",
    # LLMs / GenAI
    "llm",
    "large language model",
    "fine-tuning",
    "lora",
    "qlora",
    "peft",
    "hugging face",
    "huggingface",
    "transformers",
    "langchain",
    "llamaindex",
    "rag",
    "prompt engineering",
    "generative ai",
    "genai",
    "gpt",
    "nlp",
    "natural language processing",
    # Deep learning / AI
    "deep learning",
    "machine learning",
    "ml",
    "ai",
    "artificial intelligence",
    "neural networks",
    "cnn",
    "computer vision",
    "image classification",
    "object detection",
    "gan",
    "speech recognition",
    "tts",
    "reinforcement learning",
    "rlhf",
    # MLOps / infra
    "mlops",
    "mlflow",
    "kubeflow",
    "bentoml",
    "triton",
    "vllm",
    "tensorrt",
    "docker",
    "kubernetes",
    "k8s",
    "terraform",
    "ansible",
    "jenkins",
    "gitlab ci",
    "ci/cd",
    "cicd",
    "github actions",
    "argo",
    # Data / cloud
    "spark",
    "apache spark",
    "hadoop",
    "airflow",
    "prefect",
    "dagster",
    "etl",
    "elt",
    "data pipelines",
    "data engineering",
    "kafka",
    "apache flink",
    "apache beam",
    "dbt",
    "snowflake",
    "bigquery",
    "databricks",
    "redshift",
    "delta lake",
    "aws",
    "gcp",
    "google cloud",
    "azure",
    "cloud",
    # Backend / systems
    "fastapi",
    "flask",
    "django",
    "rest",
    "rest api",
    "graphql",
    "grpc",
    "microservices",
    "redis",
    "postgresql",
    "mongodb",
    "neo4j",
    "sql",
    "database",
    "distributed systems",
    "ray",
    "horovod",
    "deepspeed",
    "megatron",
    "inference optimization",
    "model serving",
    "quantization",
    "pruning",
    "distillation",
    # Languages
    "c++",
    "cpp",
    "rust",
    "go",
    "golang",
    "java",
    "scala",
    # Misc
    "feature engineering",
    "statistical modeling",
    "forecasting",
    "time series",
    "bayesian",
    "optimization",
    "hyperparameter tuning",
    "optuna",
    "weights & biases",
    "wandb",
    "observability",
    "monitoring",
    "prometheus",
    "grafana",
    "datadog",
    "open source",
    "open-source",
    "research",
    "paper",
    "publication",
    "haystack",
}


def _normalize_skill(skill: str) -> str:
    """Lowercase and strip a skill name."""
    return skill.strip().lower()


def _skill_matches_jd(skill: str) -> bool:
    """Check if a skill name matches any JD keyword."""
    ns = _normalize_skill(skill)
    if ns in JD_SKILL_KEYWORDS:
        return True
    # Substring check in both directions
    for kw in JD_SKILL_KEYWORDS:
        if kw in ns or ns in kw:
            return True
    return False


class FeatureScorer:
    """Compute a 0–1 feature score for a candidate based on JD fit."""

    def _matched_skills(self, candidate: dict) -> list[str]:
        """Return the list of candidate skill names that match JD requirements."""
        skills = candidate.get("skills", [])
        matched = []
        for skill in skills:
            if not isinstance(skill, dict):
                continue
            name = skill.get("name", "")
            if name and _skill_matches_jd(name):
                matched.append(name)
        return matched

    def _experience_score(self, years: float) -> float:
        """Score experience: optimal at 5–9 years, partial credit outside."""
        if years < 0:
            return 0.0
        if 5 <= years <= 9:
            return 1.0
        if years < 5:
            return years / 5.0
        # years > 9: diminishing returns
        return max(0.0, 1.0 - (years - 9) / 20.0)

    def _signal_score(self, signals: dict) -> float:
        """Score behavioral signals into a single 0–1 value."""
        if not signals:
            return 0.0

        response_rate = max(0.0, min(1.0, signals.get("recruiter_response_rate", 0.0)))
        open_to_work = 1.0 if signals.get("open_to_work_flag", False) else 0.0
        completeness = max(0.0, min(1.0, signals.get("profile_completeness_score", 0.0) / 100.0))
        interview_rate = max(0.0, min(1.0, signals.get("interview_completion_rate", 0.0)))
        offer_rate = max(0.0, min(1.0, signals.get("offer_acceptance_rate", 0.0)))
        github = max(0.0, min(1.0, signals.get("github_activity_score", 0.0) / 10.0))

        return round(
            response_rate * 0.30
            + open_to_work * 0.20
            + completeness * 0.15
            + interview_rate * 0.15
            + offer_rate * 0.10
            + github * 0.10,
            4,
        )

    def score(self, candidate: dict) -> float:
        """Return a 0–1 feature score for the candidate."""
        profile = candidate.get("profile", {})
        signals = candidate.get("redrob_signals", {})

        matched = self._matched_skills(candidate)
        skill_score = min(1.0, len(matched) / 8.0)

        years = profile.get("years_of_experience", 0.0)
        exp_score = self._experience_score(years)

        sig_score = self._signal_score(signals)

        feature = round(skill_score * 0.45 + exp_score * 0.30 + sig_score * 0.25, 4)
        return feature

    def matched_skills_count(self, candidate: dict) -> int:
        """Return the number of skills matched against JD requirements."""
        return len(self._matched_skills(candidate))
