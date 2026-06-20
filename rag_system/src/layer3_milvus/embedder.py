"""Embedding model — wraps sentence-transformers for vector generation.

Uses BAAI/bge-large-zh-v1.5 (1024-dim), stored under project models/ directory.
"""

from typing import Optional

import numpy as np
from loguru import logger

from src.config import get_config


class Embedder:
    """Singleton embedding model for Milvus vector search."""

    _instance: Optional["Embedder"] = None

    def __init__(self) -> None:
        if Embedder._instance is not None:
            return
        self._config = get_config()
        self._model = None
        self._load_model()
        Embedder._instance = self

    def __new__(cls) -> "Embedder":
        if cls._instance is None:
            instance = super().__new__(cls)
            instance.__init__()
        return cls._instance

    @classmethod
    def get_instance(cls) -> "Embedder":
        return cls()

    def _load_model(self) -> None:
        """Load the embedding model from project models/ directory."""
        try:
            from sentence_transformers import SentenceTransformer
            from pathlib import Path

            model_name = "BAAI/bge-small-zh-v1.5"
            cache_dir = str(Path(__file__).resolve().parent.parent.parent / "models")
            device = self._config.LLM_DEVICE
            logger.info(f"Loading embedding model: {model_name} (cache={cache_dir}, device={device})")
            try:
                self._model = SentenceTransformer(
                    model_name,
                    device=device,
                    cache_folder=cache_dir,
                )
            except Exception:
                logger.warning(f"Failed on {device}, retrying on cpu...")
                self._model = SentenceTransformer(
                    model_name,
                    device="cpu",
                    cache_folder=cache_dir,
                )
            # Warm up
            _ = self._model.encode("warmup", show_progress_bar=False)
            dim = self._model.get_sentence_embedding_dimension()
            logger.info(f"Embedding model loaded. dim={dim}")
        except Exception as e:
            logger.error(f"Failed to load embedding model: {e}")
            self._model = None

    def is_available(self) -> bool:
        return self._model is not None

    def encode(self, text: str) -> np.ndarray:
        """Encode a single text to a normalized embedding vector.

        Returns a zero vector if the model is unavailable.
        """
        if self._model is None:
            logger.warning("Embedding model unavailable, returning zero vector.")
            return np.zeros(self._config.MILVUS_EMBEDDING_DIM, dtype=np.float32)

        embedding = self._model.encode(
            text,
            normalize_embeddings=True,  # for IP similarity
            show_progress_bar=False,
        )
        return embedding.astype(np.float32)

    def encode_batch(self, texts: list[str]) -> np.ndarray:
        """Encode a batch of texts."""
        if self._model is None:
            dim = self._config.MILVUS_EMBEDDING_DIM
            return np.zeros((len(texts), dim), dtype=np.float32)

        embeddings = self._model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return embeddings.astype(np.float32)
