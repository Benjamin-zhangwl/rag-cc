"""Integration-style tests for the /api/rag endpoint using FastAPI TestClient."""

import pytest
from fastapi.testclient import TestClient

# Adjust import based on execution context
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.main import app

client = TestClient(app)


class TestRagEndpoint:
    def test_missing_required_fields(self):
        """Request missing required fields should return 422."""
        resp = client.post("/api/rag", json={"query": "hello"})
        assert resp.status_code == 422

    def test_empty_query(self):
        """Empty query should be rejected by validation."""
        resp = client.post(
            "/api/rag",
            json={
                "section_id": "s1",
                "user_id": "u1",
                "dept_id": "d1",
                "user_level": 3,
                "query": "",
            },
        )
        # Pydantic min_length=1 should reject
        assert resp.status_code == 422

    def test_invalid_user_level(self):
        """user_level outside 1-5 should be rejected."""
        resp = client.post(
            "/api/rag",
            json={
                "section_id": "s1",
                "user_id": "u1",
                "dept_id": "d1",
                "user_level": 99,
                "query": "测试问题",
            },
        )
        assert resp.status_code == 422

    def test_valid_request_returns_response(self):
        """Valid request should always get a RagResponse (even if backends are down)."""
        resp = client.post(
            "/api/rag",
            json={
                "section_id": "s1",
                "user_id": "u1",
                "dept_id": "d1",
                "user_level": 3,
                "query": "如何查询账户余额？",
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "answer" in data
        assert "source" in data
        assert "confidence" in data
        assert "cached" in data

    def test_long_query_accepted(self):
        """Query within 2000 chars should be accepted."""
        q = "如何" + "操作" * 500  # ~2000 chars with Chinese chars
        resp = client.post(
            "/api/rag",
            json={
                "section_id": "s1",
                "user_id": "u1",
                "dept_id": "d1",
                "user_level": 2,
                "query": q[:2000],
            },
        )
        assert resp.status_code == 200
