"""Database client — MySQL with automatic SQLite fallback.

Priority: MySQL > SQLite (zero-config, no Docker needed for dev).
"""

import sqlite3
from typing import Optional

import pymysql
from dbutils.pooled_db import PooledDB
from loguru import logger

from src.config import get_config

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS rag_faq (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    question    TEXT        NOT NULL,
    answer      TEXT        NOT NULL,
    dept_id     TEXT        NOT NULL DEFAULT '*',
    min_level   INTEGER     NOT NULL DEFAULT 1,
    frequency   INTEGER     NOT NULL DEFAULT 0,
    created_at  DATETIME    DEFAULT CURRENT_TIMESTAMP,
    updated_at  DATETIME    DEFAULT CURRENT_TIMESTAMP
)
"""


class MySQLClient:
    """Singleton DB client. Tries MySQL first; falls back to local SQLite."""

    _instance: Optional["MySQLClient"] = None

    def __init__(self) -> None:
        if MySQLClient._instance is not None:
            return
        self._available = False
        self._backend = "sqlite"
        self._pool = None
        self._sqlite_path = None

        config = get_config()

        # 1) Try MySQL
        try:
            self._pool = PooledDB(
                creator=pymysql,
                maxconnections=10,
                mincached=2,
                blocking=True,
                host=config.MYSQL_HOST,
                port=config.MYSQL_PORT,
                user=config.MYSQL_USER,
                password=config.MYSQL_PASSWORD,
                database=config.MYSQL_DATABASE,
                charset=config.MYSQL_CHARSET,
                cursorclass=pymysql.cursors.DictCursor,
                connect_timeout=5,
            )
            self._ensure_tables_mysql()
            self._available = True
            self._backend = "mysql"
            MySQLClient._instance = self
            logger.info(f"DB: MySQL connected ({config.MYSQL_HOST}:{config.MYSQL_PORT})")
            return
        except Exception as e:
            logger.warning(f"MySQL unavailable ({config.MYSQL_HOST}:{config.MYSQL_PORT}): {e}")

        # 2) Fallback to SQLite
        import os
        sqlite_dir = os.path.join(os.path.dirname(__file__), "..", "..", "middleware_data")
        os.makedirs(sqlite_dir, exist_ok=True)
        self._sqlite_path = os.path.join(sqlite_dir, "rag.db")
        self._conn = sqlite3.connect(self._sqlite_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute(_SCHEMA_SQL)
        self._conn.commit()
        self._available = True
        self._backend = "sqlite"
        MySQLClient._instance = self
        logger.info(f"DB: SQLite fallback ({self._sqlite_path})")

    def __new__(cls) -> "MySQLClient":
        if cls._instance is None:
            instance = super().__new__(cls)
            instance.__init__()
        return cls._instance

    @classmethod
    def get_instance(cls) -> "MySQLClient":
        return cls()

    @property
    def available(self) -> bool:
        return self._available

    @property
    def backend(self) -> str:
        return self._backend

    def _ensure_tables_mysql(self) -> None:
        conn = self._pool.connection()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """CREATE TABLE IF NOT EXISTS rag_faq (
                        id INT AUTO_INCREMENT PRIMARY KEY, question TEXT NOT NULL,
                        answer TEXT NOT NULL, dept_id VARCHAR(64) NOT NULL DEFAULT '*',
                        min_level INT NOT NULL DEFAULT 1, frequency INT NOT NULL DEFAULT 0,
                        created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                        updated_at DATETIME DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
                        INDEX idx_dept (dept_id), INDEX idx_level (min_level)
                    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4"""
                )
                conn.commit()
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # FAQ operations — unified interface
    # ------------------------------------------------------------------

    def get_faq_corpus(self) -> list[dict]:
        if not self._available:
            return []
        try:
            if self._backend == "mysql":
                conn = self._pool.connection()
                try:
                    with conn.cursor() as cur:
                        cur.execute(
                            "SELECT id, question, answer, dept_id, min_level, frequency "
                            "FROM rag_faq ORDER BY frequency DESC"
                        )
                        return cur.fetchall()
                finally:
                    conn.close()
            else:
                cur = self._conn.execute(
                    "SELECT id, question, answer, dept_id, min_level, frequency "
                    "FROM rag_faq ORDER BY frequency DESC"
                )
                return [dict(r) for r in cur.fetchall()]
        except Exception as e:
            logger.error(f"DB query error: {e}")
            return []

    def insert_faq(self, question: str, answer: str, dept_id: str = "*", min_level: int = 1) -> int:
        if not self._available:
            return -1
        try:
            if self._backend == "mysql":
                conn = self._pool.connection()
                try:
                    with conn.cursor() as cur:
                        cur.execute(
                            "INSERT INTO rag_faq (question, answer, dept_id, min_level) VALUES (%s,%s,%s,%s)",
                            (question, answer, dept_id, min_level),
                        )
                        conn.commit()
                        return cur.lastrowid
                finally:
                    conn.close()
            else:
                cur = self._conn.execute(
                    "INSERT INTO rag_faq (question, answer, dept_id, min_level) VALUES (?,?,?,?)",
                    (question, answer, dept_id, min_level),
                )
                self._conn.commit()
                return cur.lastrowid
        except Exception as e:
            logger.error(f"DB insert error: {e}")
            return -1

    def get_faq_count(self) -> int:
        if not self._available:
            return 0
        try:
            if self._backend == "mysql":
                conn = self._pool.connection()
                try:
                    with conn.cursor() as cur:
                        cur.execute("SELECT COUNT(*) AS cnt FROM rag_faq")
                        return cur.fetchone()["cnt"]
                finally:
                    conn.close()
            else:
                cur = self._conn.execute("SELECT COUNT(*) AS cnt FROM rag_faq")
                return cur.fetchone()["cnt"]
        except Exception:
            return 0

    def get_faq_by_id(self, faq_id: int) -> Optional[dict]:
        if not self._available:
            return None
        try:
            if self._backend == "mysql":
                conn = self._pool.connection()
                try:
                    with conn.cursor() as cur:
                        cur.execute(
                            "SELECT id, question, answer, dept_id, min_level, frequency FROM rag_faq WHERE id=%s",
                            (faq_id,),
                        )
                        return cur.fetchone()
                finally:
                    conn.close()
            else:
                cur = self._conn.execute(
                    "SELECT id, question, answer, dept_id, min_level, frequency FROM rag_faq WHERE id=?",
                    (faq_id,),
                )
                row = cur.fetchone()
                return dict(row) if row else None
        except Exception as e:
            logger.error(f"DB query error: {e}")
            return None

    def update_frequency(self, faq_id: int) -> None:
        if not self._available:
            return
        try:
            if self._backend == "mysql":
                conn = self._pool.connection()
                try:
                    with conn.cursor() as cur:
                        cur.execute("UPDATE rag_faq SET frequency=frequency+1 WHERE id=%s", (faq_id,))
                        conn.commit()
                finally:
                    conn.close()
            else:
                self._conn.execute("UPDATE rag_faq SET frequency=frequency+1 WHERE id=?", (faq_id,))
                self._conn.commit()
        except Exception:
            pass
