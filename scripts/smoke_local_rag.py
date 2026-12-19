"""Real-model local retrieval integration check; no generation API calls.

Install requirements/local.lock. Model weights must already be cached unless
--allow-model-download is supplied. All corpus/index mutations use a temp folder.
"""

import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    """Ingest real PDF/Markdown, embed, store, retrieve/rerank and verify provenance."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-model-download", action="store_true")
    args = parser.parse_args()
    if not args.allow_model_download:
        os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["EMBEDDING_DEVICE"] = "cpu"
    os.environ["AWS_EC2_METADATA_DISABLED"] = "true"
    with TemporaryDirectory(prefix="agriculture-local-smoke-") as directory:
        root = Path(directory)
        for key, folder in (("RAG_DATA_DIR", "data"), ("RAG_DOCUMENTS_DIR", "documents"),
                            ("RAG_LOG_DIR", "logs"), ("GA_RAG_TRACE_DIR", "traces")):
            os.environ[key] = str(root / folder)
        documents = root / "documents"
        documents.mkdir()
        text = "Soil moisture measurements and weather observations guide irrigation timing and support water conservation."
        (documents / "guide.MD").write_text(text, encoding="utf-8")

        from pypdf import PdfWriter
        from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
        writer = PdfWriter()
        page = writer.add_blank_page(width=600, height=800)
        font = DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                                 NameObject("/Subtype"): NameObject("/Type1"),
                                 NameObject("/BaseFont"): NameObject("/Helvetica")})
        page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"):
            DictionaryObject({NameObject("/F1"): writer._add_object(font)})})
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 10 Tf 20 700 Td ({text}) Tj ET".encode("ascii"))
        page[NameObject("/Contents")] = writer._add_object(stream)
        writer.write(documents / "guide.PDF")
        writer.close()

        from src.ingest import ingest_documents
        from src.infrastructure.query_runtime import KnowledgeRetriever
        from src.utils.index_manifest import check_manifest
        build = ingest_documents()
        assert build["documents"] == 2 and build["chunks"] >= 2, build
        assert check_manifest()["ok"]
        retriever = KnowledgeRetriever()
        try:
            matches = retriever.retrieve("What guides irrigation timing?", top_k=2)
            assert matches and all(item["id"] and item["text"] for item in matches)
            assert all("rerank_score" in item for item in matches)
        finally:
            retriever.close()
        (documents / "guide.MD").write_text(text + " Source content changed.")
        try:
            check_manifest()
        except RuntimeError:
            pass
        else:
            raise AssertionError("Edited corpus must invalidate index provenance")
        print(json.dumps({"status": "passed", "provider_calls": 0,
                          "real_embedding_and_reranker": True,
                          "quality_benchmark": False, "documents": build["documents"],
                          "chunks": build["chunks"]}))


if __name__ == "__main__":
    main()
