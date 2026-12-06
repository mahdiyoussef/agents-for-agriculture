"""Curated offline evaluation suite for satellite farm monitoring and field chat."""

from __future__ import annotations

import json
import tempfile
from datetime import timedelta
from pathlib import Path

import numpy as np

from src.api.app import create_app
from src.api.auth import issue_token
from src.api.settings import APISettings
from src.application.services import FieldChatService, ServiceNotFoundError, verify_narrative_grounding
from src.infrastructure.satellite import imagery, worker
from src.infrastructure.satellite.store import MonitorStore, claim, enqueue, now

BOUNDARY = {
    "type": "Polygon",
    "coordinates": [[
        [-121.82, 38.52], [-121.818, 38.52], [-121.818, 38.522],
        [-121.82, 38.522], [-121.82, 38.52],
    ]],
}


def run_curated_evaluation() -> dict:
    """Execute deterministic geospatial, chat-grounding, and access-boundary checks."""
    checks: list[dict[str, object]] = []
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "eval.sqlite3"
        store = MonitorStore(db_path)
        settings = APISettings(
            jwt_secret="eval-secret-key-at-least-32-characters-long",
            require_auth=True,
        )
        # 1. Geospatial check: disjoint masks excluded & patch area measured
        import io

        buf_a, buf_b = io.BytesIO(), io.BytesIO()
        np.savez_compressed(buf_a, ndvi=np.array([[0.6, np.nan, 0.7]], dtype="float32"))
        np.savez_compressed(buf_b, ndvi=np.array([[0.4, 0.5, np.nan]], dtype="float32"))
        stats, delta = imagery.compare(buf_a.getvalue(), buf_b.getvalue(), 3)
        patches = imagery.analyze_change_patches(delta, resolution_m=10, threshold=-0.10)
        checks.append({
            "name": "geospatial_disjoint_mask_exclusion",
            "passed": (not stats["usable"]) and stats["valid_pixels"] == 1 and patches["affected_pixels"] == 1,
        })

        # 2. Seed farm, field, and two observations
        today = now().date()
        d1 = (today - timedelta(days=20)).isoformat()
        d2 = (today - timedelta(days=5)).isoformat()
        with store.write() as db:
            db.execute("INSERT INTO farms VALUES('farm-a','alice','Pilot Farm')")
            db.execute("INSERT INTO farms VALUES('farm-b','bob','Other Farm')")
            _, crs, area = imagery.validate_boundary(BOUNDARY)
            db.execute("INSERT INTO fields VALUES('field-a','farm-a','North',1,1,NULL)")
            db.execute(
                "INSERT INTO boundaries VALUES('field-a',1,?,?,?)",
                (json.dumps(BOUNDARY), crs, area),
            )
            enqueue(db, "field-a", 1, d1, d2, "backfill")
            job = claim(db)

        def item(day, nir):
            assets = {
                key: {"href": key, "value": value}
                for key, value in {
                    "scl": 4, "nir": nir, "red": 0.15, "green": 0.15,
                    "blue": 0.10, "nir08": 0.40, "swir16": 0.20,
                }.items()
            }
            return {"id": day, "properties": {"datetime": f"{day}T18:00:00Z"}, "assets": assets}

        orig_discover, orig_read = imagery.discover, imagery.read_band
        try:
            imagery.discover = lambda *_: {"a": [item(d1, 0.45)], "b": [item(d2, 0.28)]}
            imagery.read_band = lambda asset, grid, categorical=False: np.full(
                (grid["height"], grid["width"]), asset["value"], dtype="float32"
            )
            worker.run_job(store, job)
        finally:
            imagery.discover, imagery.read_band = orig_discover, orig_read

        chat = FieldChatService(store, settings)

        # 3. Date ambiguity check
        ambig = chat.answer(
            farm_id="farm-a", owner="alice", field_id="field-a",
            question=f"What happened on {d2}?",
        )
        checks.append({
            "name": "chat_date_ambiguity_prompt",
            "passed": "start and end dates" in ambig["answer"].lower() and ambig["evidence"] == [],
        })

        # 4. Cross-farm / cross-owner denial check
        denied = False
        try:
            chat.answer(
                farm_id="farm-a", owner="bob", field_id="field-a",
                question="What changed in the last 30 days?",
            )
        except ServiceNotFoundError:
            denied = True
        checks.append({"name": "zero_cross_farm_disclosure", "passed": denied})

        # 5. Claim support + definitive diagnosis caveat
        diag = chat.answer(
            farm_id="farm-a", owner="alice", field_id="field-a",
            question="Can you confirm the disease and which fungicide to apply? What changed?",
        )
        grounded = verify_narrative_grounding(
            diag["answer"],
            {"evidence": diag["evidence"], "comparison": diag["comparison"], "context": diag["context"]},
        )
        checks.append({
            "name": "chat_claim_grounding_and_diagnosis_caveat",
            "passed": grounded and "cannot provide a definitive agronomic diagnosis" in diag["answer"].lower(),
        })

        # Ensure app factory + token issuance smoke works cleanly
        _ = create_app(settings, validate_settings=False)
        _ = issue_token("alice", "user", settings)

    passed = sum(1 for item in checks if item["passed"])
    return {
        "total": len(checks),
        "passed": passed,
        "all_passed": passed == len(checks),
        "checks": checks,
    }


def main() -> None:
    report = run_curated_evaluation()
    print(json.dumps(report, indent=2))
    if not report["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
