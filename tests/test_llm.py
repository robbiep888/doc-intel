"""Tests for the LLM extraction layer's validation-and-retry logic.

No real API calls are made: a fake client returns scripted responses, which
lets us exercise the retry path deterministically and for free.
"""

from types import SimpleNamespace

import pytest

from app import llm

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

# Missing required fields -> Pydantic validation must fail.
INVALID_INVOICE = {"invoice_number": "INV-1"}


def _tool_response(tool_input: dict) -> SimpleNamespace:
    """Mimic the shape of an API response whose content is one tool_use block."""
    block = SimpleNamespace(
        type="tool_use", id="toolu_test", name="record_invoice", input=tool_input
    )
    return SimpleNamespace(content=[block])


class FakeMessages:
    def __init__(self, responses: list[SimpleNamespace]) -> None:
        self._responses = responses
        self.calls: list[dict] = []

    def create(self, **kwargs) -> SimpleNamespace:
        self.calls.append(kwargs)
        return self._responses[len(self.calls) - 1]


class FakeClient:
    def __init__(self, responses: list[SimpleNamespace]) -> None:
        self.messages = FakeMessages(responses)


@pytest.fixture
def use_fake_client(monkeypatch: pytest.MonkeyPatch):
    """Install a fake Anthropic client; returns a factory taking scripted responses."""

    def _install(responses: list[SimpleNamespace]) -> FakeClient:
        client = FakeClient(responses)
        monkeypatch.setattr(llm, "_get_client", lambda: client)
        return client

    return _install


def test_valid_response_on_first_attempt(use_fake_client) -> None:
    client = use_fake_client([_tool_response(VALID_INVOICE)])

    result = llm.extract_invoice("some invoice text")

    assert result.invoice_number == "INV-1"
    assert len(client.messages.calls) == 1


def test_retries_once_with_validation_error_feedback(use_fake_client) -> None:
    client = use_fake_client([_tool_response(INVALID_INVOICE), _tool_response(VALID_INVOICE)])

    result = llm.extract_invoice("some invoice text")

    assert result.total == result.subtotal
    assert len(client.messages.calls) == 2
    # The retry request must carry the error back as a tool_result.
    retry_messages = client.messages.calls[1]["messages"]
    tool_result = retry_messages[-1]["content"][0]
    assert tool_result["type"] == "tool_result"
    assert tool_result["is_error"] is True
    assert "validation" in tool_result["content"].lower()


def test_gives_up_after_one_retry(use_fake_client) -> None:
    client = use_fake_client([_tool_response(INVALID_INVOICE), _tool_response(INVALID_INVOICE)])

    with pytest.raises(llm.ExtractionFailedError):
        llm.extract_invoice("some invoice text")

    assert len(client.messages.calls) == 2
