# doc-intel

A document intelligence pipeline: upload a messy PDF (invoice, bank
statement, ...), get validated, structured JSON out — with every result
stored, reviewable, and correctable, and extraction accuracy measured
against a ground-truth test set.

Built with FastAPI, Claude (tool-use structured output), Postgres, and an
automatic OCR fallback for scanned documents.

## Architecture

```
                ┌─────────────────────────────────────────────────────────────┐
                │                        FastAPI (main.py)                    │
   PDF upload ─▶│  routing · upload checks · error mapping · review endpoints │
                └──────┬──────────────────────────────────────────────┬───────┘
                       ▼                                              ▼
        ┌─────────────────────────────┐                ┌────────────────────────┐
        │   extraction.py             │                │   db.py (Postgres)     │
        │   pdfplumber text layer;    │                │   documents +          │
        │   per-page OCR fallback     │                │   extractions tables   │
        │   (poppler + tesseract)     │                │   (audit trail, jsonb, │
        └──────────────┬──────────────┘                │   human corrections)   │
                       ▼                               └────────────────────────┘
        ┌─────────────────────────────┐
        │   llm.py (Claude)           │      schema files (app/schemas/*.json)
        │   forced tool call built    │◀──── one file per document type:
        │   from the schema file;     │      prompt contract + validator +
        │   jsonschema validation;    │      API contract in one place
        │   one retry with the error  │
        └─────────────────────────────┘
```

The flow for one request: the PDF's text layer is read with pdfplumber;
any page without one (a scan) is rendered by poppler and read by tesseract
OCR — decided automatically, per page. The text goes to Claude as a forced
tool call whose input schema comes from the document type's JSON Schema
file; the response is validated against that same schema, and on failure
the validation error is sent back to the model for exactly one retry.
Every document and every attempt (including failures) is recorded in
Postgres for review.

### Design decisions worth knowing

- **Tool-use structured output, not "please return JSON".** Forcing a tool
  call (`tool_choice`) guarantees parsed JSON shaped by a schema — no
  fence-stripping or prose parsing. Validation + one retry stays as the
  safety net, with the validation error fed back as a failed tool result.
- **Document types are configuration, not code.** One JSON Schema file in
  `app/schemas/` defines a type's prompt instructions (property
  descriptions), its validator, and the API contract. Adding a type = one
  file, zero code changes. The schema also encodes policy — e.g. bank
  statements force `account_number_last4` so full account numbers are
  redacted at extraction time.
- **Validation proves form, evaluation proves truth.** The schema can
  reject `"420.5"`; it cannot catch a wrong-but-well-formed total. That's
  what the ground-truth evaluation (below) measures.
- **Raw SQL through psycopg.** Two tables don't justify an ORM; every
  query is visible and reviewable. A productionized version would adopt
  SQLAlchemy + Alembic migrations once the schema evolves with live data.
- **All config via environment variables** (`.env` locally): the API key,
  the model, and one `DATABASE_URL` — the app never knows how Postgres is
  running, so laptop → Docker → managed database is a config change only.

## Accuracy

Measured by `python -m eval.run_eval`: 22 synthetic documents (13
invoices, 9 bank statements; 6 scanned/image-only) run through the real
pipeline and compared field-by-field against known ground truth.

Latest run (2026-07-17, model `claude-opus-4-8`):

| Slice | Fields correct | Accuracy |
| --- | --- | --- |
| **Overall** | **466 / 466** | **100.0%** |
| Invoices (13 docs) | 285 / 285 | 100.0% |
| Bank statements (9 docs) | 181 / 181 | 100.0% |
| Scanned documents (6 of the 22) | 133 / 133 | 100.0% |

Every field group (dates, money amounts, line items, transactions,
redacted account numbers) scored 100% — including documents that went
through the OCR path. Honest caveat: these are synthetic documents with
clean layouts and computer-generated "scans"; real-world crumpled,
skewed, or low-light scans will do worse, which is exactly what this
harness exists to measure as the test set grows harder.

Regenerate anytime — the sample set is deterministic (seeded generator,
committed alongside its output), so numbers are reproducible.

## Known limitations

Two limitations found by testing on real documents. Both are cases the
system currently cannot *detect*, which is what makes them worth naming —
each has a standard fix that would be the natural next iteration.

- **The model cannot signal a wrong document type.** Extraction forces a
  tool call for the requested type, so a document that doesn't match (e.g.
  a résumé sent as `bank_statement`) still produces schema-valid output,
  recorded as `succeeded`. Validation checks *shape*, not whether the
  document is even the right kind. A production version would add a
  classification/confidence step, or an "is this the expected type?" field
  the model can answer, so a mismatch surfaces as data instead of a
  confident-but-meaningless result.

- **The fast path trusts the embedded text layer unconditionally.** OCR
  only runs when a page has *no* text layer. A page that has a *corrupt*
  text layer — e.g. a PDF whose font subset maps ligatures wrongly, so
  "automation" is stored as "automaKon" — is trusted and passed to the
  model as-is, and the model faithfully copies the garbage. There is no
  quality check to notice a garbled text layer and fall back to OCR (which,
  reading the correctly-rendered pixels, would often be more accurate). A
  production version would score text-layer quality and prefer OCR when it
  looks unreliable.

## Setup

Requirements: Python 3.12+, Postgres 16, and two Homebrew packages for the
OCR path (needed by the app for scanned PDFs *and* by the test suite):

```bash
brew install tesseract poppler
brew services start postgresql@16
createdb docintel

python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

cp .env.example .env   # then set ANTHROPIC_API_KEY and DATABASE_URL
```

## Run

```bash
uvicorn app.main:app --reload
```

Open **http://127.0.0.1:8000/** for the review UI: upload a PDF, browse
processed documents, inspect the raw extracted text and every model
attempt, and save schema-validated corrections.

Or use the API directly (interactive docs at `/docs`):

| Endpoint | Purpose |
| --- | --- |
| `POST /extract?document_type=invoice` | Upload a PDF, get validated JSON + stored ids |
| `GET /documents` | Recent documents, newest first, with latest status |
| `GET /documents/{id}` | One document: raw text + every extraction attempt |
| `PUT /extractions/{id}/correction` | Store a human-corrected result (schema-validated) |
| `GET /document-types` | List supported document types |
| `GET /health` | Liveness probe |

```bash
# Digital invoice
curl -s -X POST http://127.0.0.1:8000/extract \
  -F "file=@sample_docs/invoice_acme.pdf;type=application/pdf" | python3 -m json.tool

# Scanned bank statement (image-only PDF -> OCR path)
curl -s -X POST "http://127.0.0.1:8000/extract?document_type=bank_statement" \
  -F "file=@sample_docs/bank_statement_coastal_scanned.pdf;type=application/pdf" | python3 -m json.tool
```

## Storage

Two tables: `documents` (one row per upload, including extracted raw text)
and `extractions` (one row per LLM attempt — failures included, plus an
optional human `corrected_data` beside the model's answer, never over it).
The schema is applied idempotently from `app/schema.sql` at startup.

## Sample documents & evaluation

`sample_docs/` contains synthetic documents only (no real data), generated
by a committed, seeded script that also records the correct answer for
every file:

```bash
python sample_docs/generate_samples.py   # rebuild PDFs + ground_truth.json
python -m eval.run_eval                  # score the pipeline (real API calls)
```

## Development

```bash
pytest          # 37 tests; LLM faked (no API calls), Postgres integration
                # tests run against a throwaway <dbname>_test database
ruff check .    # lint
ruff format .   # format
```

## Adding a document type

Create `app/schemas/<name>.json` with a `description` and an
`input_schema` (JSON Schema; property descriptions double as extraction
instructions to the model). That's the entire change — the API,
validation, and UI dropdown pick it up automatically:

```bash
curl -s -X POST "http://127.0.0.1:8000/extract?document_type=<name>" -F "file=@..."
```
