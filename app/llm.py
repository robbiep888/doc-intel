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
from anthropic.types import Message, ToolUseBlock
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
    """Return the shared Anthropic client, creating it on first use."""
    global _client
    if _client is None:
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise MissingAPIKeyError(
                "ANTHROPIC_API_KEY is not set. Copy .env.example to .env and add your key."
            )
        _client = anthropic.Anthropic()
    return _client


def _find_tool_use(response: Message) -> ToolUseBlock:
    """Return the tool_use block from an API response."""
    for block in response.content:
        if block.type == "tool_use":
            return block
    # Should never happen: tool_choice forces a tool call. Guard anyway so a
    # surprise API change fails loudly instead of with a confusing NameError.
    raise ExtractionFailedError("Model response contained no tool call.")


def _validation_feedback(
    response: Message, tool_use: ToolUseBlock, error: ValidationError
) -> list[dict]:
    """Build the messages that report a validation failure back to the model."""
    error_report = (
        "The extracted data failed schema validation:\n"
        f"{error}\n\n"
        "Call record_invoice again with corrected data."
    )
    # The API requires every tool_use block to be answered by a tool_result in
    # the next user turn, so the correction travels as a failed tool result —
    # both the correct protocol and a precise retry signal.
    tool_result = {
        "type": "tool_result",
        "tool_use_id": tool_use.id,
        "is_error": True,
        "content": error_report,
    }
    assistant_turn = {"role": "assistant", "content": response.content}
    user_turn = {"role": "user", "content": [tool_result]}
    return [assistant_turn, user_turn]


def extract_invoice(document_text: str) -> InvoiceData:
    """Ask Claude to extract invoice data from raw text, validated against the schema."""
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

        tool_use = _find_tool_use(response)
        try:
            return InvoiceData.model_validate(tool_use.input)
        except ValidationError as error:
            last_error = error
            messages.extend(_validation_feedback(response, tool_use, error))

    raise ExtractionFailedError(
        f"Model output failed validation after {MAX_ATTEMPTS} attempts: {last_error}"
    )
