"""Measure field-level extraction accuracy against the known ground truth.

Runs every PDF in sample_docs/ through the real pipeline (text extraction,
OCR where needed, and real Claude API calls), then compares each extracted
field against ground_truth.json — the correct answers the sample generator
recorded when it built the documents.

This is the truth-check the API itself cannot do: schema validation proves
an answer is well-FORMED, only comparison against known answers proves it
is CORRECT.

Usage (from the repo root; costs ~1 API call per document):
    python -m eval.run_eval
"""

import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from app import extraction, llm
from app.models import load_document_type

SAMPLE_DOCS = Path(__file__).parent.parent / "sample_docs"
GROUND_TRUTH_PATH = SAMPLE_DOCS / "ground_truth.json"


@dataclass
class FieldComparison:
    """The outcome of comparing one field: expected vs what the model said."""

    path: str
    expected: object
    actual: object
    matched: bool


def flatten_fields(value: object, prefix: str = "") -> dict[str, object]:
    """Turn nested JSON into a flat {path: value} dict.

    {"a": {"b": 1}, "c": [2, 3]} becomes {"a.b": 1, "c[0]": 2, "c[1]": 3},
    so every leaf value gets one comparable, nameable path.
    """
    flat: dict[str, object] = {}
    if isinstance(value, dict):
        for key, child in value.items():
            child_prefix = key
            if prefix:
                child_prefix = f"{prefix}.{key}"
            flat.update(flatten_fields(child, child_prefix))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            flat.update(flatten_fields(child, f"{prefix}[{index}]"))
    else:
        flat[prefix] = value
    return flat


def compare_extractions(expected: dict, actual: dict) -> list[FieldComparison]:
    """Compare two extraction results field by field, from the truth's viewpoint.

    Every field in `expected` is scored; a field the model omitted counts as
    a miss. Extra fields the model invented can't occur (the schemas set
    additionalProperties: false), so they aren't scored.
    """
    expected_fields = flatten_fields(expected)
    actual_fields = flatten_fields(actual)

    results = []
    for path in sorted(expected_fields):
        expected_value = expected_fields[path]
        actual_value = actual_fields.get(path, "<missing>")
        # Plain == also treats 1 and 1.0 as equal, which is what we want
        # for quantities.
        matched = expected_value == actual_value
        results.append(
            FieldComparison(
                path=path, expected=expected_value, actual=actual_value, matched=matched
            )
        )
    return results


def general_path(path: str) -> str:
    """Collapse list indexes so per-field stats aggregate: 'x[3].y' -> 'x[].y'."""
    return re.sub(r"\[\d+\]", "[]", path)


def evaluate_document(filename: str, truth_entry: dict) -> list[FieldComparison]:
    """Run one sample document through the real pipeline and score it."""
    pdf_bytes = (SAMPLE_DOCS / filename).read_bytes()
    doc_type = load_document_type(truth_entry["document_type"])
    expected = truth_entry["data"]

    try:
        text = extraction.extract_text(pdf_bytes)
        actual = llm.extract_document(text, doc_type)
    except Exception as error:  # noqa: BLE001 - any failure means zero credit
        # A document the pipeline couldn't process at all scores 0 on every
        # field; the reason is shown in place of the extracted values.
        failure_note = f"<pipeline failed: {error}>"
        return [
            FieldComparison(path=path, expected=value, actual=failure_note, matched=False)
            for path, value in sorted(flatten_fields(expected).items())
        ]

    return compare_extractions(expected, actual)


def print_report(all_results: dict[str, list[FieldComparison]]) -> None:
    """Print per-document, per-field, and overall accuracy tables."""
    print("\nPer document:")
    for filename, comparisons in all_results.items():
        correct = sum(1 for c in comparisons if c.matched)
        print(f"  {filename:<42} {correct:>3}/{len(comparisons)} fields correct")

    # Aggregate by field name (list indexes collapsed) across all documents.
    field_totals: dict[str, list[int]] = {}
    for comparisons in all_results.values():
        for comparison in comparisons:
            key = general_path(comparison.path)
            totals = field_totals.setdefault(key, [0, 0])
            totals[1] += 1
            if comparison.matched:
                totals[0] += 1

    print("\nPer field:")
    for field_name in sorted(field_totals):
        correct, total = field_totals[field_name]
        percentage = 100 * correct / total
        print(f"  {field_name:<38} {correct:>4}/{total:<4} {percentage:6.1f}%")

    all_comparisons = [c for comparisons in all_results.values() for c in comparisons]
    mismatches = [c for c in all_comparisons if not c.matched]

    if mismatches:
        print("\nMismatches:")
        for filename, comparisons in all_results.items():
            for comparison in comparisons:
                if not comparison.matched:
                    print(
                        f"  {filename} :: {comparison.path}: "
                        f"expected {comparison.expected!r}, got {comparison.actual!r}"
                    )

    correct = len(all_comparisons) - len(mismatches)
    percentage = 100 * correct / len(all_comparisons)
    print(f"\nOverall: {correct}/{len(all_comparisons)} fields correct ({percentage:.1f}%)")


def main() -> None:
    """Evaluate every sample document and print the accuracy report."""
    load_dotenv()
    ground_truth = json.loads(GROUND_TRUTH_PATH.read_text())

    print(f"Evaluating {len(ground_truth)} documents (one real API call each)...")
    all_results: dict[str, list[FieldComparison]] = {}
    for filename in sorted(ground_truth):
        all_results[filename] = evaluate_document(filename, ground_truth[filename])
        correct = sum(1 for c in all_results[filename] if c.matched)
        total = len(all_results[filename])
        print(f"  done: {filename} ({correct}/{total})", file=sys.stderr)

    print_report(all_results)


if __name__ == "__main__":
    main()
