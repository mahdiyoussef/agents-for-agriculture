"""Legacy ingestion paths keep their exports and script exit behavior."""

import importlib
import runpy
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import pytest


@pytest.mark.parametrize(
    "name, exports",
    [
        ("ingest", ("ingest_documents", "main")),
        ("reingest", ("clear_existing_data", "run_semantic_ingestion", "main")),
    ],
)
def test_legacy_ingestion_exports_and_script_entrypoint(monkeypatch, name, exports):
    # Isolate dispatch from model loading and destructive ingestion operations.
    canonical = ModuleType(f"src.{name}")
    for export in exports:
        setattr(canonical, export, Mock(return_value=7))
    monkeypatch.setitem(sys.modules, canonical.__name__, canonical)
    legacy_name = f"src.adapters.cli.{name}"
    monkeypatch.delitem(sys.modules, legacy_name, raising=False)
    try:
        legacy = importlib.import_module(legacy_name)
        for export in exports:
            assert getattr(legacy, export) is getattr(canonical, export)

        script = Path(__file__).resolve().parents[1] / "src" / "adapters" / "cli" / f"{name}.py"
        # Exercise direct execution without relying on the caller's working directory.
        monkeypatch.chdir(script.parent)
        monkeypatch.setattr(sys, "path", sys.path.copy())
        if name == "reingest":
            with pytest.raises(SystemExit) as exc:
                runpy.run_path(str(script), run_name="__main__")
            assert exc.value.code == 7
        else:
            runpy.run_path(str(script), run_name="__main__")
        canonical.main.assert_called_once_with()
    finally:
        sys.modules.pop(legacy_name, None)
