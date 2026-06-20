# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

A2A multi-agent RAG system with four-layer retrieval pipeline, built on Python/FastAPI. Integrates with Spring Light frontend via `POST /api/rag`.

## Architecture

```
Spring Light (section_id, user_id, dept_id, user_level, query)
    ↓
POST /api/rag → src/api/routes.py  (pipeline orchestrator)
    ↓
Layer 1: BM25 on MySQL FAQ table (threshold 0.8 softmax)
    │   src/layer1_bm25/bm25.py + threshold.py
    │   hit → permission check → Redis cache → return directly
    ↓   miss
Layer 2: A2A agent dispatch (MasterAgent → RouterAgent)
    │   src/layer2_a2a/protocol.py, master_agent.py, router_agent.py
    │   denoise → split → context augment → validate → reflect (max 2 iterations)
    ↓
Layer 3: Milvus vector search with permission filtering
    │   src/layer3_milvus/embedder.py (bge-small-zh-v1.5, 512-dim, CPU)
    │   src/layer3_milvus/client.py (permission filter by dept_id + user_level, dedup)
    ↓
Layer 4: LLM generation → Redis cache → return
        src/layer4_llm/qwen.py (OpenAI-compatible client, defaults to DeepSeek)
        src/layer4_llm/generator.py (RAG prompt when docs exist, direct mode otherwise)
```

## Key design decisions

- **All modules use singleton pattern** via `get_instance()` classmethod. First call initializes, subsequent calls return same instance.
- **Graceful degradation everywhere**: DB falls back MySQL→SQLite, LLM falls back API→empty string, Embedder falls back CUDA→CPU, Redis/Milvus return empty/None when unavailable. The app never crashes on missing middleware.
- **Permission model**: `dept_id` match OR resource is `'*'` (public), AND `user_level >= min_level`. Checked at BM25 hit and Milvus post-filter.
- **A2A protocol** is a simplified in-process implementation (TaskMessage → AgentCard → AgentResponse), not Google's full A2A spec. RouterAgent handles denoise/split/validate/reflect. MasterAgent orchestrates. AgentRegistry supports dynamic registration for future agents.
- **Redis cache key**: `{section_id}:{user_id}:{query_sha256[:16]}`. History stored as list at `history:{section_id}:{user_id}`.

## Commands

```bash
# Setup (first time)
conda create -n rag_env python=3.11 -y
conda activate rag_env
pip install -r requirements.txt

# Start backend
cd rag_system
python run.py                              # http://localhost:8000
# API docs: http://localhost:8000/docs

# Start Streamlit self-test frontend
streamlit run frontend/chat_app.py --server.port 8501

# Start middleware (requires Docker Desktop running)
docker-compose up -d                       # MySQL:3307 Redis:6380 Milvus:19531

# Seed test FAQ data
python tools/seed_data.py

# Run all tests
python -m pytest tests/ -v

# Run specific test file
python -m pytest tests/test_a2a.py -v

# Health check
curl http://localhost:8000/api/health
```

## Configuration

Two-layer config: `config.yaml` (defaults) → `.env` (overrides via `DEEPSEEK_API_KEY` etc.). Read by `src/config.py` singleton.

Critical env vars:
- `DEEPSEEK_API_KEY` — LLM API key (required for LLM generation)
- `DEEPSEEK_BASE_URL` — defaults to `https://api.deepseek.com/v1`
- `MYSQL_HOST`/`MYSQL_PORT` — MySQL connection (falls back to SQLite if unavailable)

## Where to extend

- **New A2A sub-agent**: Create agent class with `process(task: TaskMessage) -> AgentResponse`, register via `AgentRegistry().register(card)`. See `router_agent.py` for pattern.
- **Dynamic thresholds**: `config.yaml` → `bm25.threshold`. For hot-reload, add Redis polling in `ThresholdDecider`.
- **New document source**: Add to `layer3_milvus/client.py` insert methods, update `embedder.py` for new embedding model.
