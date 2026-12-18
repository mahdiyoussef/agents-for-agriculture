"""Compatibility entry point for :mod:`src.ingest`.

Keep legacy imports and direct script execution while sharing one implementation.
"""

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.ingest import ingest_documents, main

__all__ = ['ingest_documents', 'main']


if __name__ == "__main__":
    main()
