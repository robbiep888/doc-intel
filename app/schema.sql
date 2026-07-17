-- doc-intel database schema.
-- Applied automatically on startup; every statement is idempotent
-- (IF NOT EXISTS), so running it against an existing database is a no-op.

-- One row per uploaded PDF.
CREATE TABLE IF NOT EXISTS documents (
    id          BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    filename    TEXT NOT NULL,
    document_type TEXT NOT NULL,
    raw_text    TEXT NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- One row per LLM extraction attempt against a document. Failed attempts
-- are recorded too (status = 'failed' with an error message) so there is
-- an audit trail of what the model did, not just its successes.
CREATE TABLE IF NOT EXISTS extractions (
    id          BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    document_id BIGINT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    model       TEXT NOT NULL,
    status      TEXT NOT NULL CHECK (status IN ('succeeded', 'failed')),
    data        JSONB,
    error       TEXT,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- The review endpoints always fetch extractions by document; without this
-- index that lookup would scan the whole table.
CREATE INDEX IF NOT EXISTS idx_extractions_document_id ON extractions (document_id);
