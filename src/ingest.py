"""Canonical PDF/Markdown ingestion with explicit inventory and provenance."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.utils.index_manifest import MANIFEST_PATH, document_inventory, expected_manifest, write_manifest


def ingest_documents(reset_store: bool = False, *, documents_dir: Path | None = None,
                     dry_run: bool = False):
    """Build a complete index; existing indexes require an explicit reset.

    Dry runs need no model libraries and mutate no index. Parsing exclusions fail
    the build rather than publishing a manifest for documents that were skipped.
    """
    from src.config.config import DOCUMENTS_DIR
    root = Path(documents_dir or DOCUMENTS_DIR).resolve()
    inventory = document_inventory(root)
    if dry_run:
        report = {"kind": "ingest-inventory", "documents": inventory, "count": len(inventory)}
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return report
    if not inventory:
        raise ValueError("No PDF or Markdown source documents were found")
    build_snapshot = expected_manifest(root)
    from src.document_processing.processor import DocumentProcessor
    from src.embeddings.generator import EmbeddingGenerator
    from src.embeddings.vector_store import VectorStore
    from src.knowledge_graph.graph_builder import KnowledgeGraphBuilder

    processor = DocumentProcessor(root)
    chunks = processor.process_all_documents(save_chunks=False)
    if not chunks or any(row["status"] != "indexed" for row in processor.processing_report):
        raise RuntimeError("Source parsing was incomplete; inspect the sources before rebuilding")
    store = VectorStore()
    if store.count() and not reset_store:
        raise RuntimeError("An index already exists. Use --reset for a complete rebuild")
    embedder = EmbeddingGenerator()
    embeddings = embedder.generate_embeddings([chunk.text for chunk in chunks], show_progress=True)
    embedder.finalize()
    # Detect source edits during the build; never publish mixed-snapshot evidence.
    if inventory != document_inventory(root):
        raise RuntimeError("Source documents changed during indexing")
    MANIFEST_PATH.unlink(missing_ok=True)
    if reset_store:
        store.reset()
    metadatas = [chunk.to_dict() for chunk in chunks]
    for metadata in metadatas:
        metadata.pop("text", None)
    store.add_documents(ids=[chunk.chunk_id for chunk in chunks], embeddings=embeddings,
                        documents=[chunk.text for chunk in chunks], metadatas=metadatas)
    if store.count() != len(chunks):
        raise RuntimeError("Stored chunk count does not match the source build")
    graph = KnowledgeGraphBuilder()
    graph.build_from_chunks([{"chunk_id": c.chunk_id, "text": c.text, "metadata": c.to_dict()} for c in chunks])
    graph.save()
    processor.processed_chunks = chunks
    processor.save_chunks()
    manifest = write_manifest(documents_dir=root, build_snapshot=build_snapshot,
                              extra={"source_inventory": inventory, "chunks": len(chunks)})
    return {"kind": "ingest-build", "documents": len(inventory), "chunks": len(chunks), "manifest": manifest}


def main():
    """Retain the legacy ingestion entry point and add a non-mutating inventory mode."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reset", action="store_true", help="Replace an existing index")
    parser.add_argument("--documents", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    report = ingest_documents(args.reset, documents_dir=args.documents, dry_run=args.dry_run)
    if not args.dry_run:
        print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
