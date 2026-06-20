"""API routes — POST /api/rag  that orchestrates the 4-layer pipeline."""

import hashlib
import traceback
from typing import Optional

from fastapi import APIRouter, Request
from loguru import logger

from src.models import ErrorResponse, RagRequest, RagResponse
from src.config import get_config
from src.permissions.access_control import AccessControl
from src.cache.redis_client import RedisClient

router = APIRouter(prefix="/api", tags=["RAG"])


# ---------------------------------------------------------------------------
# pipeline helpers (lazy imports to avoid circular deps)
# ---------------------------------------------------------------------------

def _run_bm25(query: str) -> tuple[Optional[dict], float, list[dict]]:
    """Returns (best_match, max_score, all_candidates_with_scores)."""
    from src.layer1_bm25.bm25 import BM25Scorer
    from src.layer1_bm25.threshold import ThresholdDecider

    scorer = BM25Scorer.get_instance()
    candidates = scorer.search(query)
    decider = ThresholdDecider()
    normalized = decider.softmax_normalize(candidates)
    decider.threshold = get_config().BM25_THRESHOLD

    best = decider.best_above_threshold(normalized)
    if best:
        return best, best["score"], normalized
    return None, 0.0, normalized


def _run_a2a(query: str, user_info: dict, history: list[str]) -> str:
    """Returns refined query from A2A agent chain."""
    from src.layer2_a2a.master_agent import MasterAgent

    master = MasterAgent()
    return master.process(query, user_info, history)


def _run_milvus(query: str, dept_id: str, user_level: int) -> list[dict]:
    """Returns top-k documents from Milvus with permission filter."""
    from src.layer3_milvus.client import MilvusClient
    from src.layer3_milvus.embedder import Embedder

    embedder = Embedder.get_instance()
    vector = embedder.encode(query)

    client = MilvusClient.get_instance()
    results = client.search(
        query_vector=vector,
        dept_id=dept_id,
        user_level=user_level,
        top_k=get_config().MILVUS_TOP_K,
    )
    return client.deduplicate(results)


def _run_llm(
    query: str,
    documents: list[dict],
    user_info: dict,
    history: list[str],
) -> str:
    """Generate final answer with Qwen."""
    from src.layer4_llm.generator import AnswerGenerator

    gen = AnswerGenerator()
    return gen.generate(query, documents, user_info, history)


# ---------------------------------------------------------------------------
# route
# ---------------------------------------------------------------------------

@router.post(
    "/rag",
    response_model=RagResponse,
    responses={400: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
)
async def rag_query(req: RagRequest, request: Request):
    """
    Main RAG endpoint — receives parameters from Spring Light:
      - section_id, user_id, dept_id, user_level, query
    """
    config: "Config" = getattr(request.app.state, "config", None) or get_config()

    try:
        # --- Step 0: Build cache key & check Redis ---
        query_hash = hashlib.sha256(req.query.encode()).hexdigest()[:16]
        cache_key = f"{req.section_id}:{req.user_id}:{query_hash}"

        redis = RedisClient.get_instance()
        cached = redis.get(cache_key)
        if cached:
            logger.info(f"Cache hit: {cache_key}")
            return RagResponse(answer=cached, source="bm25", confidence=1.0, cached=True)

        # --- Prepare user_info dict used across layers ---
        user_info = {
            "section_id": req.section_id,
            "user_id": req.user_id,
            "dept_id": req.dept_id,
            "user_level": req.user_level,
        }

        # --- Step 1: BM25 retrieval ---
        best_match, score, all_candidates = _run_bm25(req.query)

        if best_match:
            faq_entry = best_match
            # Permission check on FAQ entry
            ac = AccessControl()
            if ac.validate_faq_access(
                faq_entry.get("dept_id", ""),
                faq_entry.get("min_level", 1),
                req.dept_id,
                req.user_level,
            ):
                answer = faq_entry["answer"]
                redis.set(cache_key, answer)
                logger.info(f"BM25 hit + permission OK → cached: {cache_key}")
                return RagResponse(
                    answer=answer,
                    source="bm25",
                    confidence=round(score, 4),
                    cached=False,
                )
            else:
                logger.warning(
                    f"BM25 hit but permission denied. "
                    f"faq_dept={faq_entry.get('dept_id')} user_dept={req.dept_id}"
                )
                return RagResponse(
                    answer="您没有权限访问该信息。",
                    source="rejected",
                    confidence=0.0,
                )

        # --- Step 2: A2A agent dispatch ---
        history = redis.get_history(req.section_id, req.user_id)
        refined_query = _run_a2a(req.query, user_info, history)

        # --- Step 3: Milvus vector search ---
        documents = _run_milvus(refined_query, req.dept_id, req.user_level)

        if not documents:
            logger.info("Milvus returned no documents, falling back to query-only generation.")
            documents = []

        # --- Step 4: LLM generation ---
        answer = _run_llm(req.query, documents, user_info, history)

        # Cache & return
        redis.set(cache_key, answer)
        redis.push_history(req.section_id, req.user_id, req.query, answer)
        logger.info(f"LLM answer generated & cached: {cache_key}")

        return RagResponse(
            answer=answer,
            source="llm",
            confidence=0.85 if documents else 0.5,
            cached=False,
        )

    except Exception:
        logger.error(traceback.format_exc())
        return RagResponse(
            answer="系统内部错误，请稍后重试。",
            source="rejected",
            confidence=0.0,
        )


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------

@router.get("/health")
async def health_check():
    """Return status of all backend services."""
    from src.db.mysql_client import MySQLClient
    from src.cache.redis_client import RedisClient
    from src.layer3_milvus.client import MilvusClient
    from src.layer3_milvus.embedder import Embedder
    from src.layer4_llm.qwen import QwenClient

    db = MySQLClient.get_instance()
    redis = RedisClient.get_instance()
    milvus = MilvusClient.get_instance()
    embedder = Embedder.get_instance()
    llm = QwenClient.get_instance()

    return {
        "db": {"ok": db.available, "backend": db.backend, "faq_count": db.get_faq_count()},
        "redis": {"ok": redis.available},
        "milvus": {"ok": milvus.is_available},
        "embedder": {"ok": embedder.is_available()},
        "llm": {"ok": llm.is_available()},
    }
