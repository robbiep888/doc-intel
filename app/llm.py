"""LLM extraction layer: document text -> validated dict of extracted fields.

Uses Claude's tool-use mechanism for structured output: we define a single
"tool" whose input schema comes from the document type's schema file, then
force Claude to call it (tool_choice type="tool"). The model fills in the
tool's arguments, which the API returns as parsed JSON — more reliable than
asking for JSON in prose and parsing it out of a text response.

Safety net: the tool input is validated against the same schema with the
jsonschema library. On validation failure we send the error back to the
model (as an is_error tool result) and retry exactly once before giving up.
"""

import os

import anthropic
import jsonschema
from anthropic.types import Message, ToolUseBlock

from app.models import DocumentType

DEFAULT_MODEL = "claude-opus-4-8"

# One retry after the initial attempt, per the design spec.
MAX_ATTEMPTS = 2

SYSTEM_PROMPT_TEMPLATE = (
    "You are a document data extraction engine. You will be given the raw text "
    "of a document of this type: {description} Extract its contents faithfully: "
    "copy values exactly as they appear, do not invent data, and use null for "
    "optional fields that are not present in the document. Record the result by "
    "calling the {tool_name} tool."
)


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


def _build_tool(doc_type: DocumentType) -> dict:
    """Build the tool definition Claude must call to record its answer."""
    return {
        "name": f"record_{doc_type.name}",
        "description": f"Record the structured data extracted from a {doc_type.name}.",
        "input_schema": doc_type.input_schema,
    }


def _find_tool_use(response: Message) -> ToolUseBlock:
    """Return the tool_use block from an API response."""
    for block in response.content:
        if block.type == "tool_use":
            return block
    # Should never happen: tool_choice forces a tool call. Guard anyway so a
    # surprise API change fails loudly instead of with a confusing NameError.
    raise ExtractionFailedError("Model response contained no tool call.")


def validate_data(data: dict, doc_type: DocumentType) -> None:
    """Check extracted data against the document type's schema; raise if invalid.

    Public because human corrections (PUT /extractions/{id}/correction) must
    pass the exact same rules as the model's own output.
    Raises jsonschema.ValidationError describing the first problem found.
    """
    # format_checker makes "format": "date" actually verify YYYY-MM-DD;
    # without it, jsonschema treats format as documentation only.
    jsonschema.validate(
        instance=data,
        schema=doc_type.input_schema,
        format_checker=jsonschema.FormatChecker(),
    )


def describe_validation_error(error: jsonschema.ValidationError) -> str:
    """Turn a validation error into a short, human-readable location + problem."""
    # absolute_path is the trail of keys/indexes to the bad value,
    # e.g. ["transactions", 2, "amount"].
    path_parts = []
    for part in error.absolute_path:
        path_parts.append(str(part))
    if not path_parts:
        return f"At (top level): {error.message}"
    location = " -> ".join(path_parts)
    return f"At {location}: {error.message}"


def _validation_feedback(
    response: Message, tool_use: ToolUseBlock, error: jsonschema.ValidationError
) -> list[dict]:
    """Build the messages that report a validation failure back to the model."""
    error_report = (
        "The extracted data failed schema validation:\n"
        f"{describe_validation_error(error)}\n\n"
        f"Call {tool_use.name} again with corrected data."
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


def current_model_name() -> str:
    """The model extract_document will use: ANTHROPIC_MODEL or the default."""
    return os.environ.get("ANTHROPIC_MODEL", DEFAULT_MODEL)


def extract_document(document_text: str, doc_type: DocumentType) -> dict:
    """Ask Claude to extract one document's data, validated against its schema."""
    client = _get_client()
    model = current_model_name()
    tool = _build_tool(doc_type)
    system_prompt = SYSTEM_PROMPT_TEMPLATE.format(
        description=doc_type.description, tool_name=tool["name"]
    )

    messages: list[dict] = [
        {
            "role": "user",
            "content": f"Extract the data from this {doc_type.name}:\n\n{document_text}",
        }
    ]

    last_error: jsonschema.ValidationError | None = None
    for _attempt in range(MAX_ATTEMPTS):
        response = client.messages.create(
            model=model,
            max_tokens=4096,
            system=system_prompt,
            tools=[tool],
            # Force the model to answer via the tool: guarantees the response
            # contains a tool_use block instead of free-form prose.
            tool_choice={"type": "tool", "name": tool["name"]},
            messages=messages,
        )

        tool_use = _find_tool_use(response)
        try:
            validate_data(tool_use.input, doc_type)
            return tool_use.input
        except jsonschema.ValidationError as error:
            last_error = error
            messages.extend(_validation_feedback(response, tool_use, error))

    raise ExtractionFailedError(
        f"Model output failed validation after {MAX_ATTEMPTS} attempts: "
        f"{describe_validation_error(last_error)}"
    )
