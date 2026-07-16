"""LLM extraction layer: document text -> validated InvoiceData.

Uses Claude's tool-use mechanism for structured output: we define a single
"tool" whose input schema is generated from the Pydantic model, then force
Claude to call it (tool_choice type="tool"). The model fills in the tool's
arguments, which the API returns as parsed JSON — more reliable than asking
for JSON in prose and parsing it out of a text response.

Safety net: the tool input is validated with Pydantic. On validation failure
we send the error back to the model (as an is_error tool result) and retry
exactly once before giving up.
"""

import os

import anthropic
from pydantic import ValidationError

from app.models import InvoiceData

DEFAULT_MODEL = "claude-opus-4-8"

# One retry after the initial attempt, per the design spec.
MAX_ATTEMPTS = 2

SYSTEM_PROMPT = (
    "You are a document data extraction engine. You will be given the raw text "
    "of an invoice. Extract its contents faithfully: copy values exactly as they "
    "appear, do not invent data, and use null for optional fields that are not "
    "present in the document. Record the result by calling the record_invoice tool."
)

# The tool's input_schema is the JSON Schema of our Pydantic model, so the
# model, the API contract, and our validator are all generated from one
# source of truth in app/models.py.
INVOICE_TOOL = {
    "name": "record_invoice",
    "description": "Record the structured data extracted from an invoice.",
    "input_schema": InvoiceData.model_json_schema(),
}


class MissingAPIKeyError(Exception):
    """ANTHROPIC_API_KEY is not configured (check your .env file)."""


class ExtractionFailedError(Exception):
    """The model could not produce schema-valid data, even after a retry."""


# Module-level singleton so every request reuses one HTTP connection pool.
# Created lazily (not at import time) so the app can be imported — e.g. by
# tests — without credentials configured.
_client: anthropic.Anthropic | None = None


def _get_client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise MissingAPIKeyError(
                "ANTHROPIC_API_KEY is not set. Copy .env.example to .env and add your key."
            )
        _client = anthropic.Anthropic()
    return _client


def extract_invoice(document_text: str) -> InvoiceData:
    """Extract structured invoice data from raw document text.

    Args:
        document_text: Plain text pulled from the PDF.

    Returns:
        A validated InvoiceData instance.

    Raises:
        MissingAPIKeyError: If no API key is configured.
        ExtractionFailedError: If validation still fails after one retry.
        anthropic.APIError: On network/API failures (handled by the caller).
    """
    client = _get_client()
    model = os.environ.get("ANTHROPIC_MODEL", DEFAULT_MODEL)

    messages: list[dict] = [
        {
            "role": "user",
            "content": f"Extract the data from this invoice:\n\n{document_text}",
        }
    ]

    last_error: ValidationError | None = None
    for _attempt in range(MAX_ATTEMPTS):
        response = client.messages.create(
            model=model,
            max_tokens=4096,
            system=SYSTEM_PROMPT,
            tools=[INVOICE_TOOL],
            # Force the model to answer via the tool: guarantees the response
            # contains a tool_use block instead of free-form prose.
            tool_choice={"type": "tool", "name": "record_invoice"},
            messages=messages,
        )

        tool_use = next(block for block in response.content if block.type == "tool_use")
        try:
            return InvoiceData.model_validate(tool_use.input)
        except ValidationError as exc:
            last_error = exc
            # Feed the validation error back as a failed tool result. The API
            # requires every tool_use block to be answered by a tool_result in
            # the next user turn, so this is both the correct protocol and a
            # precise correction signal for the retry.
            messages.append({"role": "assistant", "content": response.content})
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": tool_use.id,
                            "is_error": True,
                            "content": (
                                "The extracted data failed schema validation:\n"
                                f"{exc}\n\n"
                                "Call record_invoice again with corrected data."
                            ),
                        }
                    ],
                }
            )

    raise ExtractionFailedError(
        f"Model output failed validation after {MAX_ATTEMPTS} attempts: {last_error}"
    )
