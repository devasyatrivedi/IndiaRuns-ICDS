"""Sprint 2 — SentenceTransformer embedding wrapper."""
import torch
import numpy as np
from sentence_transformers import SentenceTransformer

_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class EmbeddingService:
    MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
    # Larger batches saturate CPU SIMD / GPU memory bus more efficiently
    BATCH_SIZE = 256

    # Shared model instance — avoids loading the transformer multiple times
    # in the same process (which can segfault on Windows).
    _model = None

    def __init__(self) -> None:
        if EmbeddingService._model is None:
            EmbeddingService._model = SentenceTransformer(self.MODEL_NAME, device=_DEVICE)
        self._model = EmbeddingService._model

    def embed(self, text: str) -> np.ndarray:
        vec = self._model.encode([text], normalize_embeddings=True)[0]
        return vec.astype("float32")

    def embed_batch(self, texts: list[str], show_progress: bool = False) -> np.ndarray:
        result = self._model.encode(
            texts,
            batch_size=self.BATCH_SIZE,
            normalize_embeddings=True,
            show_progress_bar=show_progress,
            convert_to_numpy=True,   # always returns CPU numpy, avoids GPU→numpy OOM
        )
        return np.array(result, dtype="float32")
