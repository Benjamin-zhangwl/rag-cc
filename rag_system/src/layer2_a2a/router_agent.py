"""Router Sub-Agent — denoising, splitting, context augmentation, validation.

Responsibilities:
  1. 去噪 (Denoise) — strip filler words, irrelevant chatter
  2. 拆分 (Split)  — break complex queries into sub-questions
  3. 补全上下文 (Context augment) — enrich from Redis history
  4. 校验 (Validate) — detect empty/injection/out-of-scope queries
  5. 反思优化 (Reflect & refine) — iterate with Qwen if invalid (max 2 rounds)
"""

import re
from typing import Optional

from loguru import logger

from src.config import get_config
from src.layer2_a2a.protocol import AgentCard, AgentResponse, AgentStatus, TaskMessage


class RouterAgent:
    """A2A Router sub-agent — prepares queries for downstream retrieval."""

    AGENT_ID = "router-001"
    AGENT_NAME = "QueryRouter"

    # Simple patterns for basic validation (production would use an NLI model)
    FORBIDDEN_PATTERNS = [
        r"(?i)(drop\s+table|delete\s+from|truncate|exec\s*\(|system\.)",
        r"(?i)(<script|javascript:|onerror=|onload=)",
        r"[\x00-\x08\x0b\x0c\x0e-\x1f]",  # control chars
    ]

    OUT_OF_SCOPE_KEYWORDS = [
        "写代码", "写一个程序", "帮我开发",
        "translate this", "翻译成英文",
        "生成图片", "画一个",
    ]

    def __init__(self) -> None:
        self._config = get_config()
        self.card = AgentCard(
            agent_id=self.AGENT_ID,
            name=self.AGENT_NAME,
            description="去噪、拆分、校验用户问题，输出精炼检索Query",
            capabilities=["denoise", "split", "validate", "context_augment", "reflect"],
            status=AgentStatus.IDLE,
            max_iterations=self._config.A2A_MAX_ITERATIONS,
        )

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def process(self, task: TaskMessage) -> AgentResponse:
        """Process a TaskMessage through the full Router pipeline."""
        self.card.status = AgentStatus.PROCESSING
        iteration = 0
        query = task.query
        response = AgentResponse(
            task_id=task.task_id, agent_id=self.AGENT_ID, refined_query=query
        )

        while iteration <= self._config.A2A_MAX_ITERATIONS:
            # 1. Denoise
            query = self._denoise(query)

            # 2. Context augmentation
            if self._config.A2A_ENABLE_CONTEXT_AUGMENT and task.history_context:
                query = self._augment_context(query, task.history_context)

            # 3. Split (returns original if simple)
            sub_queries = self._split(query)
            response.sub_queries = sub_queries

            # 4. Validate
            is_valid, notes = self._validate(query)
            task.is_valid = is_valid
            task.validation_notes = notes

            if is_valid:
                # Use the first (or only) sub-query as the refined query
                response.refined_query = sub_queries[0] if sub_queries else query
                response.status = "ok"
                response.notes = notes
                break
            else:
                # 5. Reflect & refine
                iteration += 1
                response.iteration = iteration
                logger.warning(
                    f"Query validation failed (iteration {iteration}): {notes}"
                )
                query = self._reflect_refine(query, notes, iteration)
                if iteration > self._config.A2A_MAX_ITERATIONS:
                    response.refined_query = query
                    response.status = "retry"
                    response.notes = f"Max iterations ({self._config.A2A_MAX_ITERATIONS}) reached. {notes}"
                    break

        self.card.status = AgentStatus.COMPLETED
        return response

    # ------------------------------------------------------------------
    # Pipeline stages
    # ------------------------------------------------------------------

    def _denoise(self, query: str) -> str:
        """Remove filler words and normalize whitespace."""
        # Common Chinese filler words
        fillers = ["嗯", "呃", "那个", "就是说", "然后", "就是"]
        for f in fillers:
            query = query.replace(f, "")
        # Collapse whitespace
        query = re.sub(r"\s+", " ", query).strip()
        return query

    def _augment_context(self, query: str, history: list[str]) -> str:
        """Prepend relevant context from conversation history.

        Simple approach: include last few exchanges as context prefix.
        Production would use a retrieval model to select most relevant history.
        """
        if not history:
            return query
        recent = history[-4:]  # last 4 Q&A exchanges
        context_prefix = "【历史对话上下文】\n" + "\n".join(recent) + "\n\n"
        return context_prefix + "【当前问题】\n" + query

    def _split(self, query: str) -> list[str]:
        """Split a complex query into sub-questions.

        Uses heuristics: detects multiple question marks, numbered items,
        contrastive patterns.
        """
        # Pattern: numbered items like "1. xxx 2. xxx 3. xxx"
        numbered = re.findall(r"\d+[\.\、\)）]\s*(.+?)(?=\s*\d+[\.\、\)）]|$)", query)
        if len(numbered) >= 2:
            trimmed = [q.strip().rstrip("。！!？?") for q in numbered if len(q.strip()) > 2]
            if len(trimmed) >= 2:
                return trimmed

        # Split on question marks or semicolons
        parts = re.split(r"[？?；;]\s*", query)
        parts = [p.strip() for p in parts if len(p.strip()) > 2]
        if len(parts) >= 2:
            # Re-attach question mark
            return [p + "？" if not p.endswith("？") else p for p in parts]

        return [query]

    def _validate(self, query: str) -> tuple[bool, str]:
        """Check if query is valid for downstream processing.

        Returns (is_valid, notes).
        """
        if not query or not query.strip():
            return False, "空问题"

        if len(query) > 2000:
            return False, "问题过长 (>2000字符)"

        # Check forbidden patterns (injection / SQL / XSS)
        for pattern in self.FORBIDDEN_PATTERNS:
            if re.search(pattern, query):
                return False, f"检测到非法注入模式"

        # Check out-of-scope
        for kw in self.OUT_OF_SCOPE_KEYWORDS:
            if kw in query:
                return False, f"问题超出业务范围: 包含 '{kw}'"

        return True, "ok"

    def _reflect_refine(self, query: str, notes: str, iteration: int) -> str:
        """Use Qwen to reflect on why the query failed and refine it.

        Falls back to heuristic cleaning if Qwen is unavailable.
        """
        try:
            from src.layer4_llm.qwen import QwenClient

            qwen = QwenClient.get_instance()
            if qwen.is_available():
                prompt = (
                    f"你的任务是优化用户问题，使其适合在知识库中检索。\n"
                    f"原始问题失败原因: {notes}\n"
                    f"原始问题: {query}\n"
                    f"第 {iteration} 轮优化。请输出优化后的问题，只输出问题文本，不要解释。"
                )
                refined = qwen.generate(prompt, max_tokens=256)
                if refined and len(refined.strip()) > 2:
                    logger.info(f"Qwen refined query: {refined[:100]}")
                    return refined.strip()
        except Exception as e:
            logger.warning(f"Qwen refinement failed, using heuristic fallback: {e}")

        # Heuristic fallback: strip potentially dangerous chars, truncate
        clean = re.sub(r"[^一-鿿\w\s，。？?！!、：:；;（）()\-\+%=]+", "", query)
        clean = re.sub(r"\s+", " ", clean).strip()
        return clean[:1000]
