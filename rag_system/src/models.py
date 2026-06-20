"""Pydantic request / response models for the RAG API."""

from typing import Optional

from pydantic import BaseModel, Field


class RagRequest(BaseModel):
    section_id: str = Field(..., description="板块/频道 ID")
    user_id: str = Field(..., description="用户 ID")
    dept_id: str = Field(..., description="部门 ID")
    user_level: int = Field(
        ..., ge=1, le=5, description="用户权限等级 1=public 5=top_secret"
    )
    query: str = Field(..., min_length=1, max_length=2000, description="用户提问")


class RagResponse(BaseModel):
    answer: str = Field(..., description="生成的回答")
    source: str = Field(
        default="bm25",
        description="回答来源: bm25 | milvus | llm | rejected",
    )
    confidence: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="置信度 (BM25 softmax score or fallback)",
    )
    cached: bool = Field(default=False, description="是否命中缓存")


class ErrorResponse(BaseModel):
    detail: str
    code: str = "internal_error"
