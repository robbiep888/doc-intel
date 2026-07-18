"""Postgres storage layer. All SQL lives in this module.

Connection details come ONLY from the DATABASE_URL environment variable.
The app never knows how Postgres is running (native, Docker, managed) —
pointing at a different server is a config change, never a code change.

Every query uses %s placeholders with values passed separately, so user
input is never spliced into SQL text (the injection-proof equivalent of
the allowlist idea in models.py: data stays data, it never becomes code).
"""

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool, PoolTimeout

SCHEMA_PATH = Path(__file__).parent / "schema.sql"

# How long to wait for a working connection before declaring the database
# unreachable. Local Postgres answers in milliseconds; 5s only matters when
# something is genuinely wrong, and failing fast beats hanging a request.
CONNECT_TIMEOUT_SECONDS = 5


class DatabaseNotConfiguredError(Exception):
    """DATABASE_URL is not set (check your .env file)."""


class DatabaseUnavailableError(Exception):
    """Could not talk to Postgres (not running, or DATABASE_URL is wrong)."""


# Module-level singleton, same pattern as the Anthropic client in llm.py:
# one pool of reusable connections shared by all requests, created lazily
# so the app can be imported without a database configured.
_pool: ConnectionPool | None = None


def _get_pool() -> ConnectionPool:
    """Return the shared connection pool, creating it (and the tables) on first use."""
    global _pool
    if _pool is None:
        database_url = os.environ.get("DATABASE_URL")
        if not database_url:
            raise DatabaseNotConfiguredError(
                "DATABASE_URL is not set. Copy .env.example to .env and fill it in."
            )
        new_pool = ConnectionPool(
            conninfo=database_url,
            # open=True: start connecting immediately (explicit because the
            # library's default is changing).
            open=True,
            min_size=1,
            max_size=10,
            timeout=CONNECT_TIMEOUT_SECONDS,
            # Rows come back as dicts keyed by column name instead of bare
            # tuples, so callers read row["filename"], not row[1].
            kwargs={"row_factory": dict_row},
        )
        _apply_schema(new_pool)
        _pool = new_pool
    return _pool


def close_pool() -> None:
    """Close the pool and forget it (used on shutdown and between test runs)."""
    global _pool
    if _pool is not None:
        _pool.close()
        _pool = None


@contextmanager
def _borrow_connection() -> Iterator[psycopg.Connection]:
    """Lend one pooled connection, translating connection failures to our error.

    A @contextmanager function works in a `with` statement: everything before
    `yield` runs on entry, the caller's block runs at the yield, and cleanup
    (returning the connection to the pool) happens on exit, even on error.
    """
    try:
        with _get_pool().connection() as connection:
            yield connection
    except (PoolTimeout, psycopg.OperationalError) as exc:
        raise DatabaseUnavailableError(
            "Could not reach Postgres. Is it running, and is DATABASE_URL correct?"
        ) from exc


def _apply_schema(pool: ConnectionPool) -> None:
    """Create the tables if they don't exist yet (idempotent, runs every startup)."""
    schema_sql = SCHEMA_PATH.read_text()
    try:
        with pool.connection() as connection:
            connection.execute(schema_sql)
    except (PoolTimeout, psycopg.OperationalError) as exc:
        # Close the half-made pool so the next request starts clean instead
        # of reusing a pool pointed at an unreachable server.
        pool.close()
        raise DatabaseUnavailableError(
            "Could not reach Postgres. Is it running, and is DATABASE_URL correct?"
        ) from exc


def insert_document(filename: str, document_type: str, raw_text: str) -> int:
    """Store one uploaded document; return its new id."""
    query = """
        INSERT INTO documents (filename, document_type, raw_text)
        VALUES (%s, %s, %s)
        RETURNING id
    """
    with _borrow_connection() as connection:
        row = connection.execute(query, (filename, document_type, raw_text)).fetchone()
    return row["id"]


def insert_extraction(
    document_id: int,
    model: str,
    status: str,
    data: dict | None,
    error: str | None,
) -> int:
    """Store one extraction attempt (succeeded or failed); return its new id."""
    query = """
        INSERT INTO extractions (document_id, model, status, data, error)
        VALUES (%s, %s, %s, %s, %s)
        RETURNING id
    """
    # Jsonb tells psycopg to store the dict in the JSONB column; None stays NULL.
    json_data = None
    if data is not None:
        json_data = Jsonb(data)
    with _borrow_connection() as connection:
        row = connection.execute(query, (document_id, model, status, json_data, error)).fetchone()
    return row["id"]


def list_documents(limit: int = 50) -> list[dict]:
    """Return the most recent documents, newest first, with their latest status."""
    query = """
        SELECT
            d.id,
            d.filename,
            d.document_type,
            d.created_at,
            -- Correlated subquery: for each document, the status of its most
            -- recent extraction attempt (NULL if none was recorded yet).
            (
                SELECT e.status
                FROM extractions e
                WHERE e.document_id = d.id
                ORDER BY e.created_at DESC, e.id DESC
                LIMIT 1
            ) AS latest_status
        FROM documents d
        ORDER BY d.id DESC
        LIMIT %s
    """
    with _borrow_connection() as connection:
        rows = connection.execute(query, (limit,)).fetchall()
    return rows


def get_document(document_id: int) -> dict | None:
    """Return one document with all its extraction attempts, or None if unknown."""
    document_query = """
        SELECT id, filename, document_type, raw_text, created_at
        FROM documents
        WHERE id = %s
    """
    extractions_query = """
        SELECT id, model, status, data, error, corrected_data, created_at
        FROM extractions
        WHERE document_id = %s
        ORDER BY id
    """
    with _borrow_connection() as connection:
        document = connection.execute(document_query, (document_id,)).fetchone()
        if document is None:
            return None
        extractions = connection.execute(extractions_query, (document_id,)).fetchall()

    document["extractions"] = extractions
    return document


def get_extraction(extraction_id: int) -> dict | None:
    """Return one extraction attempt with its document's type, or None if unknown."""
    query = """
        SELECT e.id, e.document_id, d.document_type
        FROM extractions e
        JOIN documents d ON d.id = e.document_id
        WHERE e.id = %s
    """
    with _borrow_connection() as connection:
        return connection.execute(query, (extraction_id,)).fetchone()


def set_correction(extraction_id: int, corrected_data: dict) -> None:
    """Store a human reviewer's corrected version of one extraction result."""
    query = """
        UPDATE extractions
        SET corrected_data = %s
        WHERE id = %s
    """
    with _borrow_connection() as connection:
        connection.execute(query, (Jsonb(corrected_data), extraction_id))
