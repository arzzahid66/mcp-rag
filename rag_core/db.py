"""Neon (Postgres) access: one shared connection pool + schema migration.

Notes for Neon:
- We use the *pooler* endpoint (PgBouncer). PgBouncer does not support prepared
  statements, so we disable them with prepare_threshold=None.
- autocommit=True: every statement commits on its own. When several statements
  must succeed together we wrap them in `with conn.transaction():`.
"""
from __future__ import annotations

import threading
from contextlib import contextmanager
from typing import Any, Iterator

from psycopg import Connection
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from .config import get_settings

_pool: ConnectionPool | None = None
_lock = threading.Lock()


def get_pool() -> ConnectionPool:
    """Open the pool lazily, so importing this module never needs a database."""
    global _pool
    with _lock:
        if _pool is None:
            url = get_settings().database_url
            if not url:
                raise RuntimeError("DATABASE_URL is not set (add it to mcp_project/.env)")
            _pool = ConnectionPool(
                url,
                min_size=1,
                max_size=10,
                kwargs={"autocommit": True, "prepare_threshold": None, "row_factory": dict_row},
                check=ConnectionPool.check_connection,  # Neon closes idle connections
                open=True,
            )
        return _pool


def close_pool() -> None:
    global _pool
    with _lock:
        if _pool is not None:
            _pool.close()
            _pool = None


@contextmanager
def conn() -> Iterator[Connection]:
    with get_pool().connection() as c:
        yield c


def fetch_all(sql: str, params: Any = None) -> list[dict]:
    with conn() as c:
        return c.execute(sql, params).fetchall()


def fetch_one(sql: str, params: Any = None) -> dict | None:
    with conn() as c:
        return c.execute(sql, params).fetchone()


def execute(sql: str, params: Any = None) -> None:
    with conn() as c:
        c.execute(sql, params)


SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id               BIGSERIAL PRIMARY KEY,
    email            TEXT NOT NULL UNIQUE,
    password_hash    TEXT NOT NULL,
    pinecone_key_enc TEXT,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS api_keys (
    id           BIGSERIAL PRIMARY KEY,
    user_id      BIGINT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    key_hash     TEXT NOT NULL UNIQUE,
    key_prefix   TEXT NOT NULL,
    label        TEXT NOT NULL DEFAULT '',
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_used_at TIMESTAMPTZ,
    revoked_at   TIMESTAMPTZ
);

-- Prompts are global and versioned. At most ONE active version per name.
CREATE TABLE IF NOT EXISTS prompts (
    id         BIGSERIAL PRIMARY KEY,
    name       TEXT NOT NULL,
    version    INT  NOT NULL,
    content    TEXT NOT NULL,
    is_active  BOOLEAN NOT NULL DEFAULT false,
    notes      TEXT NOT NULL DEFAULT '',
    created_by BIGINT REFERENCES users(id) ON DELETE SET NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (name, version)
);
CREATE UNIQUE INDEX IF NOT EXISTS prompts_one_active ON prompts(name) WHERE is_active;

CREATE TABLE IF NOT EXISTS documents (
    id           BIGSERIAL PRIMARY KEY,
    user_id      BIGINT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    namespace    TEXT NOT NULL UNIQUE,
    filename     TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    n_chunks     INT  NOT NULL,
    uploaded_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (user_id, content_hash)
);

-- A copy of each chunk's text: used to build eval datasets and to measure recall@k.
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id    TEXT PRIMARY KEY,
    document_id BIGINT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    idx         INT  NOT NULL,
    page        INT,
    text        TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chat_logs (
    id             BIGSERIAL PRIMARY KEY,
    user_id        BIGINT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    thread_id      TEXT NOT NULL,
    namespace      TEXT NOT NULL,
    question       TEXT NOT NULL,
    answer         TEXT NOT NULL,
    contexts       JSONB NOT NULL DEFAULT '[]',
    prompt_version INT,
    refused        BOOLEAN NOT NULL DEFAULT false,
    latency_ms     INT,
    tokens_in      INT,
    tokens_out     INT,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS eval_datasets (
    id         BIGSERIAL PRIMARY KEY,
    user_id    BIGINT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    name       TEXT NOT NULL,
    namespace  TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS eval_cases (
    id                 BIGSERIAL PRIMARY KEY,
    dataset_id         BIGINT NOT NULL REFERENCES eval_datasets(id) ON DELETE CASCADE,
    question           TEXT NOT NULL,
    reference_answer   TEXT NOT NULL DEFAULT '',
    reference_chunk_id TEXT,
    answerable         BOOLEAN NOT NULL DEFAULT true,
    tags               TEXT[] NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS eval_runs (
    id             BIGSERIAL PRIMARY KEY,
    user_id        BIGINT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    dataset_id     BIGINT NOT NULL REFERENCES eval_datasets(id) ON DELETE CASCADE,
    prompt_name    TEXT NOT NULL,
    prompt_version INT  NOT NULL,
    judge_model    TEXT NOT NULL,
    config         JSONB NOT NULL DEFAULT '{}',
    status         TEXT NOT NULL DEFAULT 'running',
    summary        JSONB,
    started_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    finished_at    TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS eval_results (
    id              BIGSERIAL PRIMARY KEY,
    run_id          BIGINT NOT NULL REFERENCES eval_runs(id) ON DELETE CASCADE,
    case_id         BIGINT NOT NULL REFERENCES eval_cases(id) ON DELETE CASCADE,
    answer          TEXT NOT NULL,
    contexts        JSONB NOT NULL DEFAULT '[]',
    scores          JSONB NOT NULL DEFAULT '{}',
    judge_reasoning JSONB NOT NULL DEFAULT '{}',
    latency_ms      INT,
    UNIQUE (run_id, case_id)
);

-- Added later: which Pinecone index the user chose / each document lives in.
ALTER TABLE users     ADD COLUMN IF NOT EXISTS pinecone_index TEXT;
ALTER TABLE documents ADD COLUMN IF NOT EXISTS pinecone_index TEXT;

-- Human labels, used to check whether the LLM judge agrees with a person.
CREATE TABLE IF NOT EXISTS human_labels (
    id         BIGSERIAL PRIMARY KEY,
    result_id  BIGINT NOT NULL REFERENCES eval_results(id) ON DELETE CASCADE,
    metric     TEXT NOT NULL,
    score      INT  NOT NULL CHECK (score BETWEEN 1 AND 5),
    user_id    BIGINT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (result_id, metric)
);
"""


def migrate() -> None:
    """Create all tables (safe to run many times), seed default prompts, set up LangGraph memory tables."""
    with conn() as c:
        c.execute(SCHEMA)
    from .prompts import seed_defaults

    seed_defaults()
    from .graph import get_checkpointer

    get_checkpointer().setup()


if __name__ == "__main__":
    migrate()
    print("Migration done.")
