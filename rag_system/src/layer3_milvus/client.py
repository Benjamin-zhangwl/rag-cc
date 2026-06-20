"""Milvus vector database client — singleton, collection management, search."""

import time
from typing import Optional

import numpy as np
from loguru import logger
from pymilvus import (
    Collection,
    CollectionSchema,
    DataType,
    FieldSchema,
    connections,
    utility,
)

from src.config import get_config
from src.permissions.access_control import AccessControl

from src.config import get_config as _get_config

# Milvus collection schema (dim from config)
_COLLECTION_FIELDS = None  # built lazily


def _build_fields():
    dim = _get_config().MILVUS_EMBEDDING_DIM
    return [
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
        FieldSchema(name="doc_id", dtype=DataType.VARCHAR, max_length=128),
        FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=65535),
        FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=dim),
        FieldSchema(name="dept_id", dtype=DataType.VARCHAR, max_length=64),
        FieldSchema(name="min_level", dtype=DataType.INT64),
    ]
_INDEX_PARAMS = {
    "metric_type": "IP",  # Inner Product (vectors must be normalized)
    "index_type": "IVF_FLAT",
    "params": {"nlist": 128},
}
_SEARCH_PARAMS = {
    "metric_type": "IP",
    "params": {"nprobe": 16},
}


class MilvusClient:
    """Singleton Milvus client with collection auto-creation and permission-aware search."""

    _instance: Optional["MilvusClient"] = None

    def __init__(self) -> None:
        if MilvusClient._instance is not None:
            return
        self._config = get_config()
        self._collection: Optional[Collection] = None
        self._connected = False
        self._connect()
        self._ensure_collection()
        MilvusClient._instance = self

    def __new__(cls) -> "MilvusClient":
        if cls._instance is None:
            instance = super().__new__(cls)
            instance.__init__()
        return cls._instance

    @classmethod
    def get_instance(cls) -> "MilvusClient":
        return cls()

    # ------------------------------------------------------------------
    # Connection
    # ------------------------------------------------------------------

    def _connect(self) -> None:
        host = self._config.MILVUS_HOST
        port = self._config.MILVUS_PORT
        try:
            connections.connect(alias="default", host=host, port=port)
            self._connected = True
            logger.info(f"Milvus connected: {host}:{port}")
        except Exception as e:
            logger.error(f"Milvus connection failed ({host}:{port}): {e}")
            self._connected = False

    def _ensure_collection(self) -> None:
        if not self._connected:
            return
        name = self._config.MILVUS_COLLECTION
        if utility.has_collection(name):
            self._collection = Collection(name)
            self._collection.load()
            logger.info(f"Milvus collection loaded: '{name}' ({self._collection.num_entities} entities)")
        else:
            schema = CollectionSchema(
                fields=_build_fields(),
                description="RAG document store with permission fields",
            )
            self._collection = Collection(name=name, schema=schema)
            # Create index on embedding
            self._collection.create_index(
                field_name="embedding", index_params=_INDEX_PARAMS
            )
            self._collection.load()
            logger.info(f"Milvus collection created: '{name}'")

    @property
    def is_available(self) -> bool:
        return self._connected and self._collection is not None

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def search(
        self,
        query_vector: np.ndarray,
        dept_id: str,
        user_level: int,
        top_k: Optional[int] = None,
    ) -> list[dict]:
        """Vector search with permission-aware post-filtering.

        Args:
            query_vector: Normalized embedding (1024-dim float32).
            dept_id: User's department for permission filtering.
            user_level: User's access level for permission filtering.
            top_k: Number of results to retrieve (default from config).

        Returns:
            List of dicts: {doc_id, text, dept_id, min_level, score}
        """
        if not self.is_available:
            logger.warning("Milvus unavailable, returning empty results.")
            return []

        top_k = top_k or self._config.MILVUS_TOP_K

        # Search with a wider margin for post-filtering
        search_top_k = top_k * 3
        try:
            results = self._collection.search(
                data=[query_vector.tolist()],
                anns_field="embedding",
                param=_SEARCH_PARAMS,
                limit=search_top_k,
                output_fields=["doc_id", "text", "dept_id", "min_level"],
            )
        except Exception as e:
            logger.error(f"Milvus search error: {e}")
            return []

        if not results or not results[0]:
            return []

        # Flatten hits
        hits = []
        for hit in results[0]:
            hits.append(
                {
                    "id": hit.id,
                    "doc_id": hit.entity.get("doc_id", ""),
                    "text": hit.entity.get("text", ""),
                    "dept_id": hit.entity.get("dept_id", "*"),
                    "min_level": hit.entity.get("min_level", 1),
                    "score": float(hit.distance),
                }
            )

        # Permission filter
        ac = AccessControl()
        filtered = ac.filter_documents(hits, dept_id, user_level)

        # Return top_k after filtering
        return filtered[:top_k]

    def deduplicate(self, results: list[dict]) -> list[dict]:
        """Deduplicate search results by doc_id, keeping highest score."""
        seen = {}
        for r in results:
            doc_id = r.get("doc_id")
            if doc_id not in seen or r["score"] > seen[doc_id]["score"]:
                seen[doc_id] = r
        deduped = sorted(seen.values(), key=lambda x: x["score"], reverse=True)
        return deduped

    # ------------------------------------------------------------------
    # Insert / Delete (for data management)
    # ------------------------------------------------------------------

    def insert(
        self,
        texts: list[str],
        embeddings: np.ndarray,
        doc_ids: list[str],
        dept_ids: list[str],
        min_levels: list[int],
    ) -> bool:
        """Batch insert documents into the collection."""
        if not self.is_available:
            return False
        try:
            data = [doc_ids, texts, embeddings, dept_ids, min_levels]
            self._collection.insert(data)
            self._collection.flush()
            logger.info(f"Inserted {len(texts)} documents into Milvus.")
            return True
        except Exception as e:
            logger.error(f"Milvus insert error: {e}")
            return False

    def delete_by_doc_id(self, doc_id: str) -> bool:
        """Delete all entries for a given doc_id."""
        if not self.is_available:
            return False
        try:
            expr = f'doc_id == "{doc_id}"'
            self._collection.delete(expr)
            self._collection.flush()
            logger.info(f"Deleted doc_id={doc_id} from Milvus.")
            return True
        except Exception as e:
            logger.error(f"Milvus delete error: {e}")
            return False

    def count(self) -> int:
        if self._collection is None:
            return 0
        try:
            return self._collection.num_entities
        except Exception:
            return 0
