"""Tests for the LLM extraction layer's validation-and-retry logic.

No real API calls are made: a fake client returns scripted responses, which
lets us exercise the retry path deterministically and for free.
"""

from types import SimpleNamespace

import pytest

from app import llm
from app.models import load_document_type

VALID_INVOICE = {
    "invoice_number": "INV-1",
    "invoice_date": "2026-01-15",
    "due_date": None,
    "vendor_name": "Vendor Co",
    "vendor_address": None,
    "customer_name": "Customer Co",
    "customer_address": None,
    "line_items": [
        {"description": "Widget", "quantity": 2, "unit_price": "10.00", "total": "20.00"}
    ],
    "subtotal": "20.00",
    "tax": None,
    "total": "20.00",
    "currency": "USD",
}

# Missing required fields -> schema validation must fail.
INVALID_INVOICE = {"invoice_number": "INV-1"}


def _tool_response(tool_input: dict) -> SimpleNamespace:
    """Build an object shaped like an API response whose content is one tool_use block."""
    block = SimpleNamespace(
        type="tool_use", id="toolu_test", name="record_invoice", input=tool_input
    )
    return SimpleNamespace(content=[block])


class FakeMessages:
    """Stands in for client.messages: records calls, returns scripted responses."""

    def __init__(self, responses: list[SimpleNamespace]) -> None:
        self._responses = responses
        self.calls: list[dict] = []

    def create(self, **kwargs) -> SimpleNamespace:
        """Record the call, then return the next scripted response in order."""
        self.calls.append(kwargs)
        response_index = len(self.calls) - 1
        return self._responses[response_index]


class FakeClient:
    """Stands in for anthropic.Anthropic: no network, no API key needed."""

    def __init__(self, responses: list[SimpleNamespace]) -> None:
        self.messages = FakeMessages(responses)


def install_fake_client(
    monkeypatch: pytest.MonkeyPatch, responses: list[SimpleNamespace]
) -> FakeClient:
    """Make app.llm use a FakeClient that plays back the given responses."""
    client = FakeClient(responses)
    monkeypatch.setattr(llm, "_get_client", lambda: client)
    return client


def test_valid_response_on_first_attempt(monkeypatch: pytest.MonkeyPatch) -> None:
    client = install_fake_client(monkeypatch, [_tool_response(VALID_INVOICE)])
    invoice_type = load_document_type("invoice")

    result = llm.extract_document("some invoice text", invoice_type)

    assert result["invoice_number"] == "INV-1"
    assert len(client.messages.calls) == 1
    # The tool Claude was forced to call must be built from the schema file.
    request = client.messages.calls[0]
    assert request["tool_choice"] == {"type": "tool", "name": "record_invoice"}
    assert request["tools"][0]["input_schema"] == invoice_type.input_schema


def test_retries_once_with_validation_error_feedback(monkeypatch: pytest.MonkeyPatch) -> None:
    client = install_fake_client(
        monkeypatch, [_tool_response(INVALID_INVOICE), _tool_response(VALID_INVOICE)]
    )
    invoice_type = load_document_type("invoice")

    result = llm.extract_document("some invoice text", invoice_type)

    assert result["total"] == "20.00"
    assert len(client.messages.calls) == 2
    # The retry request must carry the error back as a tool_result.
    retry_messages = client.messages.calls[1]["messages"]
    tool_result = retry_messages[-1]["content"][0]
    assert tool_result["type"] == "tool_result"
    assert tool_result["is_error"] is True
    assert "validation" in tool_result["content"].lower()


def test_gives_up_after_one_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    client = install_fake_client(
        monkeypatch, [_tool_response(INVALID_INVOICE), _tool_response(INVALID_INVOICE)]
    )
    invoice_type = load_document_type("invoice")

    with pytest.raises(llm.ExtractionFailedError):
        llm.extract_document("some invoice text", invoice_type)

    assert len(client.messages.calls) == 2


def test_rejects_malformed_money_string(monkeypatch: pytest.MonkeyPatch) -> None:
    """The schema's money pattern must catch prose like 'twenty dollars'."""
    bad_money = dict(VALID_INVOICE, total="twenty dollars")
    install_fake_client(monkeypatch, [_tool_response(bad_money), _tool_response(bad_money)])
    invoice_type = load_document_type("invoice")

    with pytest.raises(llm.ExtractionFailedError) as exc_info:
        llm.extract_document("some invoice text", invoice_type)

    # The error should point at the offending field, not just say "invalid".
    assert "total" in str(exc_info.value)
