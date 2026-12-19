"""Ingest-time, content-addressed index provenance (no model dependencies)."""

import hashlib
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

BASE_DIR = Path(__file__).parent.parent.parent
MANIFEST_PATH = Path(os.getenv("RAG_DATA_DIR", BASE_DIR / "data")) / "index_manifest.json"
MANIFEST_VERSION = 2
CHUNKER_VERSION = "recursive-600-90+v2-pdf-md"
PARSER_VERSION = "pdfplumber+pypdf+markdown+v2"


def document_inventory(documents_dir: Path | None = None) -> list[dict]:
    """Inventory complete PDF/Markdown bytes, not filenames or sampled prefixes."""
    root = Path(documents_dir or os.getenv("RAG_DOCUMENTS_DIR", BASE_DIR / "documents")).resolve()
    if not root.is_dir():
        raise ValueError("Document directory does not exist")
    entries = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in {".pdf", ".md"}:
            if path.is_symlink():
                raise ValueError("Symlinked source documents are not supported")
            digest = hashlib.sha256()
            with path.open("rb") as source:
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(block)
            entries.append({"path": path.relative_to(root).as_posix(), "size": path.stat().st_size,
                            "sha256": digest.hexdigest(), "format": path.suffix.lower()[1:]})
    return entries


def _read_config_values() -> dict:
    text = (BASE_DIR / "src/config/config.py").read_text(encoding="utf-8")
    model = re.search(r'"model_name":\s*"([^"]+)"', text)
    dim = re.search(r'"embedding_dimension":\s*(\d+)', text)
    return {"embedding_model": model.group(1) if model else "UNKNOWN",
            "embedding_dimension": int(dim.group(1)) if dim else -1}


def corpus_hash(documents_dir: Path = None, sample_bytes: int = 65536) -> str:
    """Hash all source bytes; sample_bytes is retained only for call compatibility."""
    root = Path(documents_dir or os.getenv("RAG_DOCUMENTS_DIR", BASE_DIR / "documents"))
    digest = hashlib.sha256(json.dumps(document_inventory(root), sort_keys=True).encode())
    metadata = root / "metadata.json"
    if metadata.is_file():
        digest.update(metadata.read_bytes())
    return digest.hexdigest()


def expected_manifest(documents_dir: Path | None = None, *, pipeline: str = "processor") -> dict:
    """Describe current inputs/configuration for a supported index pipeline."""
    if pipeline not in {"processor", "semantic"}:
        raise ValueError("Unknown indexing pipeline")
    files = ["src/config/config.py", "src/document_processing/processor.py",
             "src/document_processing/semantic_chunker.py", "src/embeddings/generator.py"]
    code = {name: hashlib.sha256((BASE_DIR / name).read_bytes()).hexdigest() for name in files}
    return {**_read_config_values(), "manifest_version": MANIFEST_VERSION, "pipeline": pipeline,
            "chunker_version": CHUNKER_VERSION if pipeline == "processor" else "semanticcontext-v2",
            "parser_version": PARSER_VERSION, "corpus_hash": corpus_hash(documents_dir), "code_hashes": code}


def write_manifest(path: Path = MANIFEST_PATH, *, documents_dir: Path | None = None,
                   pipeline: str = "processor", extra: dict | None = None,
                   build_snapshot: dict | None = None) -> dict:
    """Atomically publish provenance only after successful indexing."""
    manifest = expected_manifest(documents_dir, pipeline=pipeline)
    if build_snapshot is not None and manifest != build_snapshot:
        raise RuntimeError("Source/configuration changed during indexing; provenance was not published")
    if extra:
        if set(extra) & set(manifest):
            raise ValueError("Build metadata cannot override provenance fields")
        manifest["build"] = extra
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as target:
        temporary = Path(target.name)
        json.dump(manifest, target, ensure_ascii=False, indent=2)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return manifest


def check_manifest(path: Path = MANIFEST_PATH, *, documents_dir: Path | None = None) -> dict:
    """Fail closed on missing, legacy, corrupt or mismatched index provenance."""
    path = Path(path)
    if not path.is_file():
        raise RuntimeError("Index manifest is missing. Run ingestion; serving never creates a baseline.")
    try:
        stored = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(stored, dict):
            raise ValueError("Manifest must be an object")
        expected = expected_manifest(documents_dir, pipeline=stored.get("pipeline", "processor"))
    except (ValueError, OSError) as exc:
        raise RuntimeError("Index manifest is invalid; rebuild the index") from exc
    bad = [key for key, value in expected.items() if stored.get(key) != value]
    if bad and os.getenv("GA_RAG_ALLOW_MANIFEST_MISMATCH", "") != "1":
        raise RuntimeError(f"Index manifest mismatch on {bad}. Re-ingest with the current configuration.")
    return {"ok": not bad, "expected": expected, "stored": stored, "mismatches": bad}
