"""LLM client — OpenAI-compatible API (DeepSeek by default).

Supports any OpenAI-compatible endpoint (DeepSeek, vLLM, Ollama, etc.).
Configure via .env: DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL
"""

from typing import Optional

from loguru import logger
from openai import OpenAI

from src.config import get_config


class QwenClient:
    """Singleton LLM client via OpenAI-compatible API.

    Backward-compatible name 'QwenClient' kept for existing callers.
    """

    _instance: Optional["QwenClient"] = None

    def __init__(self) -> None:
        if QwenClient._instance is not None:
            return
        self._config = get_config()
        self._client: Optional[OpenAI] = None
        self._connect()
        QwenClient._instance = self

    def __new__(cls) -> "QwenClient":
        if cls._instance is None:
            instance = super().__new__(cls)
            instance.__init__()
        return cls._instance

    @classmethod
    def get_instance(cls) -> "QwenClient":
        return cls()

    def _connect(self) -> None:
        try:
            self._client = OpenAI(
                api_key=self._config.LLM_API_KEY,
                base_url=self._config.LLM_BASE_URL,
                timeout=120.0,
            )
            # Quick connectivity check
            models = self._client.models.list()
            logger.info(
                f"LLM API connected: {self._config.LLM_BASE_URL} "
                f"(model={self._config.LLM_MODEL_NAME})"
            )
        except Exception as e:
            self._client = None
            logger.warning(
                f"LLM API unavailable ({self._config.LLM_BASE_URL}): {e}"
            )

    def is_available(self) -> bool:
        return self._client is not None

    def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> str:
        """Generate text via API.

        Args:
            prompt: User prompt.
            system_prompt: System-level instruction.
            max_tokens: Max tokens to generate.
            temperature: Sampling temperature.

        Returns:
            Generated text, or empty string on failure.
        """
        if not self._client:
            logger.warning("LLM API unavailable, returning empty.")
            return ""

        max_tokens = max_tokens or self._config.LLM_MAX_NEW_TOKENS
        temperature = temperature or self._config.LLM_TEMPERATURE

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        try:
            response = self._client.chat.completions.create(
                model=self._config.LLM_MODEL_NAME,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            content = response.choices[0].message.content
            return (content or "").strip()
        except Exception as e:
            logger.error(f"LLM API call failed: {e}")
            return ""
