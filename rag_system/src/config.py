"""Configuration loader — reads config.yaml + .env overrides, singleton."""

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

# Load .env from project root
_ENV_FILE = Path(__file__).resolve().parent.parent / ".env"
if _ENV_FILE.exists():
    load_dotenv(_ENV_FILE)

_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"


def _load_raw() -> dict:
    with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _env(key: str, default: Any = None) -> Any:
    return os.getenv(key, default)


class Config:
    """Singleton config, lazily loaded."""

    _instance: "Config | None" = None

    def __init__(self) -> None:
        if Config._instance is not None:
            return  # singleton — already initialized
        raw = _load_raw()

        # App
        self.APP_PORT: int = int(_env("APP_PORT", raw["app"]["port"]))
        self.LOG_LEVEL: str = _env("LOG_LEVEL", raw["app"]["log_level"])
        self.LOG_DIR: str = _env("LOG_DIR", raw["app"]["log_dir"])

        # BM25
        self.BM25_THRESHOLD: float = float(
            _env("BM25_THRESHOLD", raw["bm25"]["threshold"])
        )
        self.BM25_TOP_N: int = int(raw["bm25"]["top_n"])

        # A2A
        self.A2A_MAX_ITERATIONS: int = int(raw["a2a"]["max_iterations"])
        self.A2A_ENABLE_CONTEXT_AUGMENT: bool = bool(
            raw["a2a"]["enable_context_augment"]
        )

        # Milvus
        self.MILVUS_COLLECTION: str = raw["milvus"]["collection_name"]
        self.MILVUS_TOP_K: int = int(raw["milvus"]["top_k"])
        self.MILVUS_EMBEDDING_DIM: int = int(raw["milvus"]["embedding_dim"])
        self.MILVUS_SIMILARITY_METRIC: str = raw["milvus"]["similarity_metric"]

        # LLM (OpenAI-compatible API)
        self.LLM_API_KEY: str = _env("DEEPSEEK_API_KEY", "")
        self.LLM_BASE_URL: str = _env("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
        self.LLM_MODEL_NAME: str = _env("DEEPSEEK_MODEL", "deepseek-chat")
        self.LLM_MODEL_PATH: str = _env("QWEN_MODEL_PATH", raw["llm"]["model_path"])
        self.LLM_EMBEDDING_MODEL_PATH: str = _env(
            "EMBEDDING_MODEL_PATH", raw["llm"]["embedding_model_path"]
        )
        self.LLM_DEVICE: str = _env("QWEN_DEVICE", raw["llm"]["device"])
        self.LLM_LOAD_IN_4BIT: bool = (
            _env("QWEN_LOAD_IN_4BIT", str(raw["llm"]["load_in_4bit"])).lower()
            == "true"
        )
        self.LLM_MAX_NEW_TOKENS: int = int(raw["llm"]["max_new_tokens"])
        self.LLM_TEMPERATURE: float = float(raw["llm"]["temperature"])

        # MySQL
        self.MYSQL_HOST: str = _env("MYSQL_HOST", raw["mysql"]["host"])
        self.MYSQL_PORT: int = int(_env("MYSQL_PORT", raw["mysql"]["port"]))
        self.MYSQL_USER: str = _env("MYSQL_USER", raw["mysql"]["user"])
        self.MYSQL_PASSWORD: str = _env("MYSQL_PASSWORD", raw["mysql"]["password"])
        self.MYSQL_DATABASE: str = _env("MYSQL_DATABASE", raw["mysql"]["database"])
        self.MYSQL_CHARSET: str = raw["mysql"]["charset"]

        # Redis
        self.REDIS_HOST: str = _env("REDIS_HOST", raw["redis"]["host"])
        self.REDIS_PORT: int = int(_env("REDIS_PORT", raw["redis"]["port"]))
        self.REDIS_PASSWORD: str = _env("REDIS_PASSWORD", raw["redis"]["password"])
        self.REDIS_DB: int = int(_env("REDIS_DB", raw["redis"]["db"]))
        self.REDIS_TTL_SECONDS: int = int(
            _env("REDIS_TTL_SECONDS", raw["redis"]["ttl_seconds"])
        )

        # Milvus connection
        self.MILVUS_HOST: str = _env("MILVUS_HOST", raw["milvus_conn"]["host"])
        self.MILVUS_PORT: int = int(_env("MILVUS_PORT", raw["milvus_conn"]["port"]))

        # Permissions
        self.PERMISSION_LEVELS: list[int] = raw["permissions"]["levels"]
        self.DEFAULT_LEVEL: int = int(raw["permissions"]["default_level"])

        Config._instance = self

    def __new__(cls) -> "Config":
        if cls._instance is None:
            instance = super().__new__(cls)
            instance.__init__()
        return cls._instance


def get_config() -> Config:
    return Config()
