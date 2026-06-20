"""Answer Generator — combines retrieved docs, user info, history → Qwen → answer."""

from loguru import logger

from src.config import get_config
from src.layer4_llm.qwen import QwenClient

# Prompt template for RAG answer generation
_SYSTEM_PROMPT_RAG = """你是一个专业的企业知识库助手。请严格根据【检索文档】回答用户问题。

规则：
1. 只根据【检索文档】中的内容回答，不要编造信息
2. 如果文档中找不到相关信息，诚实地说"根据现有资料无法回答该问题"
3. 回答要简洁、准确、结构化，使用中文
4. 注意用户的权限等级和部门，不要泄露超出权限的信息"""

_SYSTEM_PROMPT_DIRECT = """你是一个专业的企业知识库助手。请根据你的知识回答用户问题。

规则：
1. 回答要简洁、准确、结构化，使用中文
2. 如果不确定，请诚实说明
3. 注意用户的权限等级和部门，不要泄露敏感信息
4. 如涉及多个子问题，逐一回答"""

_USER_PROMPT_TEMPLATE = """【用户信息】
- 部门: {dept_id}
- 权限等级: {user_level} (1-5, 5最高)

【历史对话】
{history}

【当前问题】
{query}

【检索文档】
{documents}

请回答用户问题："""


class AnswerGenerator:
    """Generates final answers using Qwen + retrieved context."""

    def __init__(self) -> None:
        self._config = get_config()

    def generate(
        self,
        query: str,
        documents: list[dict],
        user_info: dict,
        history: list[str],
    ) -> str:
        """Generate an answer based on retrieved documents and user context.

        Args:
            query: The user's question (refined or original).
            documents: List of document dicts from Milvus {doc_id, text, score, ...}.
            user_info: {section_id, user_id, dept_id, user_level}.
            history: Recent conversation history strings.

        Returns:
            Generated answer string.
        """
        qwen = QwenClient.get_instance()

        if not qwen.is_available():
            return self._fallback_answer(documents)

        # Format documents
        if documents:
            doc_lines = []
            for i, doc in enumerate(documents):
                doc_lines.append(
                    f"[文档{i+1}] (相关度: {doc.get('score', 0):.3f})\n{doc.get('text', '')}"
                )
            docs_text = "\n\n".join(doc_lines)
        else:
            docs_text = "（无相关文档）"

        # Format history
        history_text = "\n".join(history[-6:]) if history else "（无历史对话）"

        # Build prompts
        prompt = _USER_PROMPT_TEMPLATE.format(
            dept_id=user_info.get("dept_id", "未知"),
            user_level=user_info.get("user_level", 1),
            history=history_text,
            query=query,
            documents=docs_text,
        )

        logger.info(
            f"Generating answer: query='{query[:60]}...', docs={len(documents)}, history={len(history)}"
        )

        system_prompt = _SYSTEM_PROMPT_RAG if documents else _SYSTEM_PROMPT_DIRECT

        answer = qwen.generate(
            prompt=prompt,
            system_prompt=system_prompt,
            max_tokens=self._config.LLM_MAX_NEW_TOKENS,
            temperature=self._config.LLM_TEMPERATURE,
        )

        return answer or self._fallback_answer(documents)

    def _fallback_answer(self, documents: list[dict]) -> str:
        """Generate a simple fallback when Qwen is unavailable."""
        if not documents:
            return "系统暂时无法生成回答，请稍后重试。"
        # Concatenate top document texts as a basic answer
        top_texts = [doc.get("text", "") for doc in documents[:3]]
        combined = "\n\n---\n\n".join(top_texts)
        return f"（离线模式）以下为相关文档内容：\n\n{combined}"
