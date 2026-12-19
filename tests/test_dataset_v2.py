"""Draft/schema validation never manufactures expert-reviewed benchmark data."""

import json

import pytest

from src.evaluation_data.validate_v2 import SPLITS, validate_dataset


def case(identifier, group):
    return {"id": identifier, "group_id": group, "question": "Which input is missing?", "task": "clarification",
            "language": "en", "answerable": False, "expected_behavior": "clarify", "origin": "synthetic",
            "review_status": "draft", "references": [], "reference_facts": []}


def write_splits(tmp_path, records):
    for split, rows in zip(SPLITS, records):
        (tmp_path / f"{split}.jsonl").write_text("\n".join(json.dumps(row) for row in rows))


def test_drafts_remain_unreviewed_and_do_not_pass_release(tmp_path):
    write_splits(tmp_path, [[case("one", "one")], [case("two", "two")], [case("three", "three")]])
    result = validate_dataset(tmp_path)
    assert result["unreviewed"] == 3
    assert result["source_truth_or_rights_verified"] is False
    with pytest.raises(ValueError, match="Unreviewed"):
        validate_dataset(tmp_path, require_reviewed=True)


def test_translation_group_leak_is_rejected(tmp_path):
    write_splits(tmp_path, [[case("one", "same")], [case("two", "same")], []])
    with pytest.raises(ValueError, match="leaks"):
        validate_dataset(tmp_path)


def test_approved_requires_review_metadata(tmp_path):
    row = {**case("one", "one"), "review_status": "approved"}
    write_splits(tmp_path, [[row], [], []])
    with pytest.raises(ValueError, match="reviewer"):
        validate_dataset(tmp_path)


def test_empty_release_population_cannot_pass(tmp_path):
    write_splits(tmp_path, [[], [], []])
    with pytest.raises(ValueError, match="nonempty"):
        validate_dataset(tmp_path, require_reviewed=True)
