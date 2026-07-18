"""Tests for the evaluation script's comparison logic (no API calls)."""

import json
from pathlib import Path

from eval.run_eval import compare_extractions, flatten_fields, general_path

SAMPLE_DOCS = Path(__file__).parent.parent / "sample_docs"


def test_flatten_gives_every_leaf_a_path() -> None:
    nested = {"a": {"b": 1}, "items": [{"x": "one"}, {"x": "two"}], "c": None}

    flat = flatten_fields(nested)

    assert flat == {"a.b": 1, "items[0].x": "one", "items[1].x": "two", "c": None}


def test_compare_scores_matches_and_misses() -> None:
    expected = {"total": "10.00", "vendor": "Acme", "items": [{"qty": 2}]}
    actual = {"total": "10.00", "vendor": "Acme Inc", "items": [{"qty": 2}]}

    results = compare_extractions(expected, actual)

    by_path = {result.path: result.matched for result in results}
    assert by_path == {"total": True, "vendor": False, "items[0].qty": True}


def test_missing_field_counts_as_a_miss() -> None:
    results = compare_extractions({"total": "10.00"}, {})

    assert len(results) == 1
    assert results[0].matched is False
    assert results[0].actual == "<missing>"


def test_int_and_float_quantities_compare_equal() -> None:
    results = compare_extractions({"qty": 1}, {"qty": 1.0})
    assert results[0].matched is True


def test_general_path_collapses_list_indexes() -> None:
    assert general_path("transactions[12].amount") == "transactions[].amount"
    assert general_path("total") == "total"


def test_ground_truth_covers_every_sample_pdf() -> None:
    """Every committed PDF must have a known answer, and vice versa."""
    truth = json.loads((SAMPLE_DOCS / "ground_truth.json").read_text())
    pdf_names = {path.name for path in SAMPLE_DOCS.glob("*.pdf")}

    assert set(truth) == pdf_names
