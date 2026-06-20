"""FastAPI application entry point."""

import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

# Ensure src/ is on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import get_config
from src.api.routes import router


def setup_logging(config) -> None:
    logger.remove()
    log_dir = Path(config.LOG_DIR)
    log_dir.mkdir(parents=True, exist_ok=True)
    logger.add(
        log_dir / "rag_{time:YYYY-MM-DD}.log",
        rotation="10 MB",
        retention="30 days",
        level=config.LOG_LEVEL,
        format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {name}:{function}:{line} | {message}",
        encoding="utf-8",
    )
    logger.add(sys.stderr, level=config.LOG_LEVEL, colorize=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup / shutdown lifecycle for middleware connections."""
    config = get_config()
    setup_logging(config)
    logger.info("Starting RAG system...")
    logger.info(
        f"MySQL={config.MYSQL_HOST}:{config.MYSQL_PORT}  "
        f"Redis={config.REDIS_HOST}:{config.REDIS_PORT}  "
        f"Milvus={config.MILVUS_HOST}:{config.MILVUS_PORT}"
    )

    # Lazy-init placeholders — connections are created per-module on first use
    app.state.config = config

    yield

    logger.info("Shutting down RAG system.")


app = FastAPI(
    title="A2A Multi-Agent RAG System",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)


def main():
    import uvicorn

    config = get_config()
    uvicorn.run(
        "src.main:app",
        host="0.0.0.0",
        port=config.APP_PORT,
        reload=False,
        log_level=config.LOG_LEVEL.lower(),
    )


if __name__ == "__main__":
    main()
