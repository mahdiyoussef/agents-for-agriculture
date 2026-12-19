"""Content-addressed manifests and non-mutating corpus inventory regressions."""

import json
from pathlib import Path
import subprocess
import sys

import pytest

from src.utils.index_manifest import check_manifest, corpus_hash, document_inventory, expected_manifest, write_manifest


def test_inventory_covers_pdf_and_markdown_and_same_size_edits(tmp_path):
    (tmp_path / "guide.PDF").write_bytes(b"pdf-a")
    (tmp_path / "notes.md").write_text("first")
    initial = corpus_hash(tmp_path)
    (tmp_path / "notes.md").write_text("other")
    assert corpus_hash(tmp_path) != initial
    initial = corpus_hash(tmp_path)
    (tmp_path / "guide.PDF").write_bytes(b"pdf-b")
    assert corpus_hash(tmp_path) != initial
    assert {row["format"] for row in document_inventory(tmp_path)} == {"pdf", "md"}
    assert all(len(row["sha256"]) == 64 for row in document_inventory(tmp_path))


def test_missing_or_legacy_manifest_is_not_created_or_accepted(tmp_path):
    path = tmp_path / "manifest.json"
    with pytest.raises(RuntimeError, match="missing"):
        check_manifest(path, documents_dir=tmp_path)
    assert not path.exists()
    path.write_text(json.dumps({"embedding_model": "legacy"}))
    with pytest.raises(RuntimeError, match="mismatch"):
        check_manifest(path, documents_dir=tmp_path)


def test_manifest_roundtrip_and_edit_detection(tmp_path):
    (tmp_path / "source.md").write_text("original")
    path = tmp_path / "manifest.json"
    write_manifest(path, documents_dir=tmp_path)
    assert check_manifest(path, documents_dir=tmp_path)["ok"]
    (tmp_path / "source.md").write_text("modified")
    with pytest.raises(RuntimeError, match="mismatch"):
        check_manifest(path, documents_dir=tmp_path)


def test_inventory_dry_run_needs_no_models_and_does_not_create_index(tmp_path):
    (tmp_path / "source.md").write_text("source evidence")
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run([sys.executable, str(root / "src/ingest.py"), "--dry-run", "--documents", str(tmp_path)],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["count"] == 1
    assert {path.name for path in tmp_path.iterdir()} == {"source.md"}


def test_manifest_rejects_changes_during_build_without_publication(tmp_path):
    source = tmp_path / "source.md"
    source.write_text("initial source")
    snapshot = expected_manifest(tmp_path)
    source.write_text("changed source")
    path = tmp_path / "manifest.json"
    with pytest.raises(RuntimeError, match="changed during indexing"):
        write_manifest(path, documents_dir=tmp_path, build_snapshot=snapshot)
    assert not path.exists()
