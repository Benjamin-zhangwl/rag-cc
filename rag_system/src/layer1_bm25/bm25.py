"""BM25 scorer — loads FAQ corpus from MySQL, builds index, scores queries."""

from typing import Optional

import jieba
from loguru import logger
from rank_bm25 import BM25Okapi

from src.config import get_config
from src.db.mysql_client import MySQLClient


class BM25Scorer:
    """Singleton BM25 index over FAQ questions."""

    _instance: Optional["BM25Scorer"] = None

    def __init__(self) -> None:
        if BM25Scorer._instance is not None:
            return
        self._config = get_config()
        self._faq_entries: list[dict] = []
        self._corpus: list[list[str]] = []
        self._bm25: Optional[BM25Okapi] = None
        self._load_faq()
        BM25Scorer._instance = self

    def __new__(cls) -> "BM25Scorer":
        if cls._instance is None:
            instance = super().__new__(cls)
            instance.__init__()
        return cls._instance

    @classmethod
    def get_instance(cls) -> "BM25Scorer":
        return cls()

    # ------------------------------------------------------------------
    # Index building
    # ------------------------------------------------------------------

    def _tokenize(self, text: str) -> list[str]:
        """Jieba tokenizer for Chinese text."""
        return [w.strip() for w in jieba.cut(text) if w.strip()]

    def _load_faq(self) -> None:
        """Load FAQ corpus from MySQL and build BM25 index."""
        db = MySQLClient.get_instance()
        self._faq_entries = db.get_faq_corpus()
        if not self._faq_entries:
            logger.warning("FAQ table is empty — BM25 index will have no entries.")
            return

        self._corpus = [
            self._tokenize(entry["question"]) for entry in self._faq_entries
        ]
        self._bm25 = BM25Okapi(self._corpus)
        logger.info(
            f"BM25 index built: {len(self._faq_entries)} FAQ entries loaded."
        )

    def reload(self) -> None:
        """Rebuild index (e.g., after FAQ updates)."""
        self._load_faq()

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def search(self, query: str, top_n: Optional[int] = None) -> list[dict]:
        """Return top-N FAQ matches with scores.

        Each result dict has: id, question, answer, dept_id, min_level, score
        """
        if self._bm25 is None or not self._faq_entries:
            return []

        top_n = top_n or self._config.BM25_TOP_N
        tokens = self._tokenize(query)
        scores = self._bm25.get_scores(tokens)

        # Pair scores with entries and sort
        scored = sorted(
            zip(self._faq_entries, scores), key=lambda x: x[1], reverse=True
        )[:top_n]

        results = []
        for entry, score in scored:
            results.append(
                {
                    "id": entry["id"],
                    "question": entry["question"],
                    "answer": entry["answer"],
                    "dept_id": entry["dept_id"],
                    "min_level": entry["min_level"],
                    "score": float(score),
                }
            )
        return results

    @property
    def entry_count(self) -> int:
        return len(self._faq_entries)
