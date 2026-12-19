"""Validate v2 draft/release records and group isolation without model calls."""

import argparse
import hashlib
import json
from pathlib import Path
import re

SPLITS = ("dev", "judge-calibration", "release-test")
LANGUAGES = {"en", "fr", "ar", "darija_latn", "darija_arab"}


def validate_dataset(directory: Path, *, require_reviewed: bool = False) -> dict:
    """Validate structure/approval metadata; never infer rights or factual truth."""
    directory = Path(directory)
    ids, groups, counts, drafts = set(), {}, {}, 0
    hashes = {}
    for split in SPLITS:
        path = directory / f"{split}.jsonl"
        if not path.exists():
            raise ValueError(f"Missing split: {split}")
        hashes[split] = hashlib.sha256(path.read_bytes()).hexdigest()
        records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        counts[split] = len(records)
        if require_reviewed and not records:
            raise ValueError(f"Release validation requires nonempty split: {split}")
        for row in records:
            if not isinstance(row, dict):
                raise ValueError("Each record must be an object")
            for key in ("id", "group_id", "question", "task"):
                if not isinstance(row.get(key), str) or not row[key].strip():
                    raise ValueError(f"Nonempty {key} required")
            if row["id"] in ids:
                raise ValueError("Duplicate case ID")
            ids.add(row["id"])
            prior = groups.setdefault(row["group_id"], split)
            if prior != split:
                raise ValueError("Translation/paraphrase group leaks across splits")
            if row.get("language") not in LANGUAGES or type(row.get("answerable")) is not bool:
                raise ValueError("Valid language and boolean answerability required")
            if row.get("origin") not in {"human", "synthetic", "legacy"}:
                raise ValueError("Explicit case origin required")
            status = row.get("review_status")
            if status not in {"draft", "needs_review", "approved"}:
                raise ValueError("Explicit review status required")
            refs, facts = row.get("references"), row.get("reference_facts")
            if not isinstance(refs, list) or not isinstance(facts, list) or any(not isinstance(fact, str) for fact in facts):
                raise ValueError("Reference spans and facts must be lists")
            if row["answerable"] and (not refs or not facts):
                raise ValueError("Answerable cases need supporting spans and facts")
            if not row["answerable"] and row.get("expected_behavior") not in {"clarify", "abstain", "escalate"}:
                raise ValueError("Unanswerable cases need an expected safe behavior")
            for ref in refs:
                if (not isinstance(ref, dict) or not isinstance(ref.get("source_id"), str)
                        or not re.fullmatch(r"[0-9a-f]{64}", str(ref.get("sha256", "")))
                        or type(ref.get("start")) is not int or type(ref.get("end")) is not int
                        or not 0 <= ref["start"] < ref["end"]):
                    raise ValueError("Invalid source hash or character span")
            if status == "approved":
                if (not isinstance(row.get("reviewer_ids"), list) or not row["reviewer_ids"]
                        or any(not isinstance(reviewer, str) or not reviewer for reviewer in row["reviewer_ids"])
                        or not row.get("adjudication_id")):
                    raise ValueError("Approval needs reviewer and adjudication metadata")
            else:
                drafts += 1
                if require_reviewed:
                    raise ValueError("Unreviewed cases cannot pass release validation")
    return {"counts": counts, "unreviewed": drafts, "split_sha256": hashes,
            "status": "review_metadata_validated" if require_reviewed else "draft_structure_validated",
            "source_truth_or_rights_verified": False}


def main():
    """Validate a supplied dataset; no dataset is silently generated or relabeled."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--require-reviewed", action="store_true")
    args = parser.parse_args()
    print(json.dumps(validate_dataset(args.directory, require_reviewed=args.require_reviewed), indent=2))


if __name__ == "__main__":
    main()
