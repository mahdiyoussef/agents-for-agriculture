"""Create a draft rights/provenance review inventory without reading model weights."""

import argparse
import json
from pathlib import Path

from src.utils.index_manifest import document_inventory


def main():
    """Print review candidates; a content hash never implies permission to redistribute."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--documents", type=Path)
    args = parser.parse_args()
    sources = [{**row, "source_id": "source-" + row["sha256"],
                "rights_status": "unreviewed", "license": None, "attribution": None,
                "authority": None, "jurisdiction": None, "effective_date": None,
                "reviewer_id": None, "public_release_allowed": False}
               for row in document_inventory(args.documents)]
    print(json.dumps({"status": "draft_requires_source_rights_review", "sources": sources},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
