"""Compatibility entry point for :mod:`src.reingest`.

Keep legacy imports and direct script execution while sharing one implementation.
"""

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.reingest import clear_existing_data, run_semantic_ingestion, main

__all__ = ['clear_existing_data', 'run_semantic_ingestion', 'main']


if __name__ == "__main__":
    sys.exit(main())
