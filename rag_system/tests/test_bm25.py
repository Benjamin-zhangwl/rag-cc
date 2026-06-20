"""Tests for BM25 scorer and threshold decider."""

import pytest
from src.layer1_bm25.threshold import ThresholdDecider


class TestThresholdDecider:
    def test_softmax_empty(self):
        assert ThresholdDecider.softmax([]) == []

    def test_softmax_single(self):
        result = ThresholdDecider.softmax([5.0])
        assert len(result) == 1
        assert abs(result[0] - 1.0) < 0.001

    def test_softmax_distribution(self):
        scores = [1.0, 2.0, 3.0]
        result = ThresholdDecider.softmax(scores)
        assert len(result) == 3
        # Higher input → higher output
        assert result[0] < result[1] < result[2]
        # Sums to 1
        assert abs(sum(result) - 1.0) < 0.001

    def test_softmax_all_equal(self):
        result = ThresholdDecider.softmax([2.0, 2.0, 2.0])
        for r in result:
            assert abs(r - 1.0 / 3) < 0.001

    def test_normalize_in_place(self):
        candidates = [
            {"id": 1, "score": 1.0},
            {"id": 2, "score": 4.0},
        ]
        decider = ThresholdDecider(threshold=0.5)
        normalized = decider.softmax_normalize(candidates)
        assert len(normalized) == 2
        assert abs(sum(c["score"] for c in normalized) - 1.0) < 0.001
        assert normalized[1]["score"] > normalized[0]["score"]

    def test_best_above_threshold_pass(self):
        candidates = [
            {"id": 1, "score": 0.2},
            {"id": 2, "score": 0.85},
        ]
        decider = ThresholdDecider(threshold=0.8)
        best = decider.best_above_threshold(candidates)
        assert best is not None
        assert best["id"] == 2

    def test_best_above_threshold_fail(self):
        candidates = [
            {"id": 1, "score": 0.3},
            {"id": 2, "score": 0.5},
        ]
        decider = ThresholdDecider(threshold=0.8)
        best = decider.best_above_threshold(candidates)
        assert best is None

    def test_best_above_threshold_empty(self):
        decider = ThresholdDecider(threshold=0.8)
        assert decider.best_above_threshold([]) is None
