"""Softmax normalization and threshold decision for BM25 scores."""

import math
from typing import Optional

from src.config import get_config


class ThresholdDecider:
    """Applies softmax normalization to BM25 scores and checks threshold."""

    def __init__(self, threshold: Optional[float] = None) -> None:
        self.threshold: float = threshold or get_config().BM25_THRESHOLD

    @staticmethod
    def softmax(scores: list[float]) -> list[float]:
        """Compute softmax over a list of scores.

        Handles edge cases: zero-length, all-zero, single-element.
        """
        if not scores:
            return []
        # Subtract max for numerical stability
        max_s = max(scores)
        exps = [math.exp(s - max_s) for s in scores]
        total = sum(exps)
        if total == 0:
            return [1.0 / len(scores)] * len(scores)
        return [e / total for e in exps]

    def softmax_normalize(self, candidates: list[dict]) -> list[dict]:
        """Apply softmax normalization to candidate scores in-place.

        Returns the same list with 'score' updated to softmax-normalized values.
        """
        if not candidates:
            return candidates
        raw_scores = [c["score"] for c in candidates]
        normed = self.softmax(raw_scores)
        for c, s in zip(candidates, normed):
            c["score"] = s
        return candidates

    def best_above_threshold(self, candidates: list[dict]) -> Optional[dict]:
        """Return the best candidate if its softmax score exceeds threshold.

        Candidates must already have normalized scores.
        """
        if not candidates:
            return None
        best = max(candidates, key=lambda c: c["score"])
        if best["score"] >= self.threshold:
            return best
        return None
