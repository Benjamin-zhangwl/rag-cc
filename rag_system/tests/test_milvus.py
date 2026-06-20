"""Tests for Milvus client deduplication and permission filtering."""

import pytest
from src.permissions.access_control import AccessControl


class TestAccessControl:
    def setup_method(self):
        self.ac = AccessControl()

    def test_public_doc_any_dept(self):
        """doc with dept_id='*' should be accessible from any dept."""
        result = self.ac.check("*", 1, "dept_hr", 3)
        assert result.allowed

    def test_dept_mismatch_denied(self):
        result = self.ac.check("dept_finance", 1, "dept_hr", 5)
        assert not result.allowed
        assert "Dept mismatch" in result.reason

    def test_level_insufficient(self):
        result = self.ac.check("dept_hr", 4, "dept_hr", 2)
        assert not result.allowed
        assert "Level insufficient" in result.reason

    def test_level_exact_match(self):
        result = self.ac.check("dept_hr", 3, "dept_hr", 3)
        assert result.allowed

    def test_level_higher_than_required(self):
        result = self.ac.check("dept_hr", 2, "dept_hr", 5)
        assert result.allowed

    def test_filter_documents(self):
        docs = [
            {"text": "doc1", "dept_id": "d1", "min_level": 1},
            {"text": "doc2", "dept_id": "d2", "min_level": 1},
            {"text": "doc3", "dept_id": "d1", "min_level": 5},
            {"text": "doc4", "dept_id": "*", "min_level": 1},
        ]
        filtered = self.ac.filter_documents(docs, "d1", 3)
        texts = {d["text"] for d in filtered}
        assert "doc1" in texts  # same dept, level ok
        assert "doc4" in texts  # public, level ok
        assert "doc2" not in texts  # wrong dept
        assert "doc3" not in texts  # right dept, level insufficient


class TestDeduplication:
    def test_dedup_by_doc_id_keeps_highest_score(self):
        """Verify deduplication logic manually (client not connected in test)."""
        results = [
            {"doc_id": "A", "score": 0.8, "text": "v1"},
            {"doc_id": "B", "score": 0.6, "text": "v2"},
            {"doc_id": "A", "score": 0.9, "text": "v3"},
        ]
        seen = {}
        for r in results:
            doc_id = r.get("doc_id")
            if doc_id not in seen or r["score"] > seen[doc_id]["score"]:
                seen[doc_id] = r
        deduped = sorted(seen.values(), key=lambda x: x["score"], reverse=True)
        assert len(deduped) == 2
        assert deduped[0]["doc_id"] == "A"
        assert deduped[0]["score"] == 0.9
        assert deduped[0]["text"] == "v3"
        assert deduped[1]["doc_id"] == "B"
