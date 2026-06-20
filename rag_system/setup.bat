@echo off
chcp 65001 >nul
echo ============================================================
echo   A2A Multi-Agent RAG System — Environment Setup
echo ============================================================
echo.

REM --- Step 1: Create conda environment ---
echo [1/4] Creating conda environment 'rag_env' with Python 3.11...
call conda create -n rag_env python=3.11 -y
if %errorlevel% neq 0 (
    echo ERROR: Failed to create conda environment.
    pause
    exit /b 1
)
echo Done.

REM --- Step 2: Install dependencies ---
echo [2/4] Installing Python dependencies...
call conda run -n rag_env pip install -r requirements.txt
if %errorlevel% neq 0 (
    echo ERROR: Failed to install dependencies.
    pause
    exit /b 1
)
echo Done.

REM --- Step 3: Create directories ---
echo [3/4] Creating project directories...
if not exist models mkdir models
if not exist logs mkdir logs
if not exist middleware_data\mysql mkdir middleware_data\mysql
if not exist middleware_data\redis mkdir middleware_data\redis
if not exist middleware_data\milvus mkdir middleware_data\milvus
if not exist middleware_data\etcd mkdir middleware_data\etcd
if not exist middleware_data\minio mkdir middleware_data\minio
echo Done.

REM --- Step 4: Copy .env ---
echo [4/4] Setting up .env...
if not exist .env (
    copy .env.example .env >nul
    echo .env created from .env.example. Please edit it with your settings.
) else (
    echo .env already exists, skipping.
)
echo Done.

echo.
echo ============================================================
echo   Setup complete!
echo.
echo   Next steps:
echo   1. Edit .env if needed
echo   2. Run: docker-compose up -d
echo   3. Run: conda activate rag_env ^&^& python -m src.main
echo ============================================================
pause
