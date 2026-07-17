"""Shared pytest fixtures.

Database tests run against a real Postgres, but never against the real
docintel database: a session-scoped fixture creates a throwaway
docintel_test database, points DATABASE_URL at it, and drops it afterward.
"""

import os
from pathlib import Path

import psycopg
import pytest
from dotenv import load_dotenv
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict, make_conninfo

from app import db

SAMPLE_DOCS = Path(__file__).parent.parent / "sample_docs"


@pytest.fixture(scope="session")
def acme_invoice_pdf() -> bytes:
    """Raw bytes of the committed synthetic Acme invoice (digital PDF)."""
    return (SAMPLE_DOCS / "invoice_acme.pdf").read_bytes()


@pytest.fixture(scope="session")
def scanned_statement_pdf() -> bytes:
    """Raw bytes of the committed scanned-style bank statement (image-only PDF)."""
    return (SAMPLE_DOCS / "bank_statement_coastal_scanned.pdf").read_bytes()


@pytest.fixture(scope="session")
def test_database():
    """Create a throwaway <dbname>_test database for the whole test run."""
    load_dotenv()
    base_url = os.environ.get("DATABASE_URL")
    if not base_url:
        pytest.skip("DATABASE_URL is not set; database tests need Postgres.")

    # Derive the test database name from the configured one (docintel ->
    # docintel_test), keeping host/user/port identical.
    settings = conninfo_to_dict(base_url)
    test_db_name = settings.get("dbname", "docintel") + "_test"
    test_url = make_conninfo(**dict(settings, dbname=test_db_name))
    # CREATE/DROP DATABASE must run while connected to some OTHER database,
    # so use the always-present "postgres" maintenance database.
    admin_url = make_conninfo(**dict(settings, dbname="postgres"))

    # autocommit: CREATE DATABASE refuses to run inside a transaction.
    with psycopg.connect(admin_url, autocommit=True) as admin:
        # sql.Identifier safely quotes a name into SQL (placeholders like %s
        # only work for values, not for names of databases/tables).
        admin.execute(sql.SQL("DROP DATABASE IF EXISTS {}").format(sql.Identifier(test_db_name)))
        admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(test_db_name)))

    # Point the app at the test database for the whole run. close_pool()
    # forgets any pool built against the old URL.
    original_url = base_url
    os.environ["DATABASE_URL"] = test_url
    db.close_pool()

    yield test_url

    db.close_pool()
    os.environ["DATABASE_URL"] = original_url
    with psycopg.connect(admin_url, autocommit=True) as admin:
        admin.execute(sql.SQL("DROP DATABASE IF EXISTS {}").format(sql.Identifier(test_db_name)))


@pytest.fixture
def fresh_tables(test_database: str):
    """Empty both tables before a test, so each test starts from nothing."""
    # The tables might not exist yet on the very first test; touching the
    # app's pool applies schema.sql on first use.
    with db._borrow_connection() as connection:
        connection.execute("TRUNCATE documents, extractions RESTART IDENTITY CASCADE")
    yield
