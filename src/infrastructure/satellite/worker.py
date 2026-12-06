"""Run with python -m src.infrastructure.satellite.worker."""

from dataclasses import dataclass
import hashlib
import json
import logging
import os
import signal
import threading
import time
from datetime import date, datetime, timedelta
from uuid import uuid4

import numpy as np

from . import imagery
from .artifacts import ArtifactStore
from .store import (
    MAX_ATTEMPTS,
    MonitorStore,
    claim,
    now,
    queue_followed,
    record_job_metrics,
    renew_lease,
    requeue_expired,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AlertConfig:
    """Configurable, versioned alert calibration and shadow-mode settings."""

    ndvi_decline_threshold: float = -0.10
    min_coherent_patch_pixels: int = 1
    cooldown_days: int = 10
    shadow_mode: bool = False
    rule_version: str = "ndvi-persistent-decline-v1"

    @classmethod
    def from_env(cls) -> "AlertConfig":
        shadow_raw = os.getenv("FARM_MONITOR_ALERT_SHADOW_MODE", "false").strip().lower()
        return cls(
            ndvi_decline_threshold=float(os.getenv("FARM_MONITOR_ALERT_NDVI_THRESHOLD", "-0.10")),
            min_coherent_patch_pixels=max(1, int(os.getenv("FARM_MONITOR_ALERT_MIN_PATCH_PIXELS", "1"))),
            cooldown_days=max(1, int(os.getenv("FARM_MONITOR_ALERT_COOLDOWN_DAYS", "10"))),
            shadow_mode=shadow_raw in {"1", "true", "yes", "on"},
        )


def _seasonal_baseline(db, field_id: str, version: int, acquired: str, current_median: float | None):
    """Compute crop-stage-aligned prior-year NDVI median (+/- 21 days) when available."""
    if current_median is None:
        return None
    acq_date = date.fromisoformat(acquired[:10])
    prior_start = (acq_date - timedelta(days=386)).isoformat()
    prior_end = (acq_date - timedelta(days=344)).isoformat()
    rows = db.execute(
        f"""
        SELECT acquired, metrics FROM current_observations
        WHERE field=? AND version=? AND algorithm=? AND {db.usable("ndvi")}
        AND substr(acquired,1,10) BETWEEN ? AND ?
        """,
        (field_id, version, imagery.VERSION, prior_start, prior_end),
    ).fetchall()
    medians = [json.loads(row["metrics"])["ndvi"]["median"] for row in rows]
    medians = [val for val in medians if val is not None]
    if not medians:
        return None
    baseline_median = float(np.median(medians))
    return {
        "window_start": prior_start,
        "window_end": prior_end,
        "sample_count": len(medians),
        "median_ndvi": round(baseline_median, 4),
        "delta_from_seasonal": round(current_median - baseline_median, 4),
    }


def detect_alert(db, job, observation_id, acquired, *, artifacts=None, alert_config=None):
    """Use two recent declines relative to a common earlier usable observation."""
    config = alert_config or AlertConfig.from_env()
    store_artifacts = artifacts or ArtifactStore.configured()

    prior = db.execute(
        """
        SELECT id,acquired,metrics,raster FROM current_observations
        WHERE field=? AND version=? AND algorithm=? AND acquired<?
        ORDER BY acquired DESC LIMIT 12
        """,
        (job["field"], job["version"], imagery.VERSION, acquired),
    ).fetchall()
    prior = [row for row in prior if json.loads(row["metrics"])["ndvi"]["usable"]]
    if len(prior) < 2:
        return
    current = db.execute("SELECT metrics,raster FROM observations WHERE id=?", (observation_id,)).fetchone()
    current_all = json.loads(current["metrics"])
    metrics = current_all["ndvi"]
    if not metrics["usable"]:
        return
    recent, baseline = prior[:2]
    if acquired[:10] == recent["acquired"][:10] or recent["acquired"][:10] == baseline["acquired"][:10]:
        return
    if db.execute(
        "SELECT 1 FROM alerts WHERE field=? AND version=? AND created>=?",
        (job["field"], job["version"], (now() - timedelta(days=config.cooldown_days)).isoformat()),
    ).fetchone():
        return

    baseline_raster = store_artifacts.get_raster(baseline["raster"])
    recent_raster = store_artifacts.get_raster(recent["raster"])
    current_raster = store_artifacts.get_raster(current["raster"])

    earlier, _ = imagery.compare(baseline_raster, recent_raster, metrics["eligible_pixels"])
    latest, latest_delta = imagery.compare(baseline_raster, current_raster, metrics["eligible_pixels"])
    if not all(
        result["usable"] and result["median"] <= config.ndvi_decline_threshold
        for result in (earlier, latest)
    ):
        return

    patches = imagery.analyze_change_patches(
        latest_delta,
        resolution_m=metrics.get("resolution_m", 10),
        threshold=config.ndvi_decline_threshold,
    )
    if patches["largest_patch_pixels"] < config.min_coherent_patch_pixels:
        return

    ndmi_change = None
    if "ndmi" in current_all:
        try:
            ndmi_change, _ = imagery.compare(
                baseline_raster, current_raster, current_all["ndmi"]["eligible_pixels"], "ndmi",
            )
        except KeyError:
            ndmi_change = None

    events = [
        dict(row)
        for row in db.execute(
            """
            SELECT id, event_type, event_date, notes FROM field_events
            WHERE field=? AND version=? AND event_date BETWEEN ? AND ?
            ORDER BY event_date DESC
            """,
            (job["field"], job["version"], baseline["acquired"][:10], acquired[:10]),
        ).fetchall()
    ]
    harvest_logged = any(item["event_type"] == "harvest" for item in events)
    management_logs = "recorded" if events else "unknown"
    seasonal = _seasonal_baseline(db, job["field"], job["version"], acquired, metrics.get("median"))

    trigger_reason = (
        f"Persistent NDVI decline across two usable acquisitions ({recent['acquired'][:10]} "
        f"and {acquired[:10]}) relative to {baseline['acquired'][:10]} "
        f"(median {latest['median']:+.2f} across {latest['coverage']:.0%} common valid area, "
        f"affecting {patches['affected_area_ha']:.2f} ha)."
    )
    if harvest_logged:
        trigger_reason += " A harvest event was logged in this window."
        scouting_check = (
            "Harvest was recorded during this period; confirm whether the decline reflects post-harvest "
            "crop removal or residue rather than unexpected stress."
        )
    elif ndmi_change and ndmi_change.get("usable") and ndmi_change["median"] <= -0.05:
        scouting_check = (
            f"Canopy moisture (NDMI) also declined ({ndmi_change['median']:+.2f}). "
            "Scout the affected patches for irrigation uniformity, water stress, or root issues."
        )
    else:
        scouting_check = (
            f"Scout the {patches['affected_area_ha']:.2f} ha of declined canopy and verify rainfall, "
            "irrigation, pest/disease pressure, or unlogged field operations."
        )

    evidence = {
        "rule": config.rule_version,
        "shadow": config.shadow_mode,
        "previous_observation": recent["id"],
        "baseline_date": baseline["acquired"][:10],
        "previous_date": recent["acquired"][:10],
        "observation_date": acquired[:10],
        "earlier": earlier,
        "latest": latest,
        "patches": patches,
        "ndmi_change": ndmi_change,
        "seasonal_baseline": seasonal,
        "management_logs": management_logs,
        "management_events": events,
        "harvest_logged": harvest_logged,
        "trigger_reason": trigger_reason,
        "scouting_check": scouting_check,
    }
    db.execute(
        """
        INSERT INTO alerts(id,field,version,baseline,observation,created,metrics,feedback,shadow)
        VALUES(?,?,?,?,?,?,?,NULL,?) ON CONFLICT DO NOTHING
        """,
        (
            uuid4().hex,
            job["field"],
            job["version"],
            baseline["id"],
            observation_id,
            now().isoformat(),
            json.dumps(evidence),
            int(config.shadow_mode),
        ),
    )


def run_job(store, job, *, artifacts=None, alert_config=None):
    store_artifacts = artifacts or ArtifactStore.configured()
    config = alert_config or AlertConfig.from_env()
    geometry = json.loads(job["geometry"])
    discovery_started_at = now()
    discovery_started = discovery_started_at.isoformat()
    t0 = time.monotonic()
    groups = imagery.discover(geometry, job["start"], job["end"])
    discovery_ms = int((time.monotonic() - t0) * 1000)

    with store.write() as db:
        if not renew_lease(db, job):
            return
        db.execute("UPDATE jobs SET total=? WHERE id=?", (len(groups), job["id"]))
        field_row = db.execute("SELECT farm FROM fields WHERE id=?", (job["field"],)).fetchone()
        farm_id = field_row["farm"] if field_row else "unknown"

    ordered = sorted(groups.items(), key=lambda pair: min(item["properties"]["datetime"] for item in pair[1]))
    processing_ms = 0
    raster_bytes = 0
    scenes_count = 0
    observations_published = 0
    latest_delay = None

    for position, (acquisition, items) in enumerate(ordered, 1):
        unique_items = {item["id"]: item for item in items}
        scene_ids = sorted(unique_items)
        fingerprints = [(item_id, unique_items[item_id]["properties"].get("updated")) for item_id in scene_ids]
        revision = hashlib.sha256(json.dumps(fingerprints).encode()).hexdigest()
        with store.write() as db:
            if not renew_lease(db, job):
                return
            existing = db.execute(
                """
                SELECT 1 FROM observations WHERE field=? AND version=? AND acquisition=? AND algorithm=? AND revision=?
                """,
                (job["field"], job["version"], acquisition, imagery.VERSION, revision),
            ).fetchone()
            if existing:
                db.execute("UPDATE jobs SET processed=? WHERE id=?", (position, job["id"]))
                continue

        proc_start = time.monotonic()
        metrics, bounds, raster = imagery.process(geometry, job["crs"], list(unique_items.values()))
        processing_ms += int((time.monotonic() - proc_start) * 1000)
        raster_bytes += len(raster)
        scenes_count += len(scene_ids)

        acquired = min(item["properties"]["datetime"] for item in items)
        scenes = [
            {
                "id": item_id,
                "collection": imagery.COLLECTION,
                "assets": {
                    name: unique_items[item_id]["assets"][name]["href"]
                    for name in ("scl", "red", "green", "blue", "nir", "nir08", "swir16")
                    if name in unique_items[item_id]["assets"]
                },
            }
            for item_id in scene_ids
        ]
        observation_id = uuid4().hex
        stored_raster = store_artifacts.put_raster(farm_id, job["field"], job["version"], observation_id, raster)

        with store.write() as db:
            if not renew_lease(db, job):
                return
            previous = db.execute(
                """
                SELECT ingested FROM current_observations WHERE field=? AND version=? AND acquisition=? AND algorithm=?
                """,
                (job["field"], job["version"], acquisition, imagery.VERSION),
            ).fetchone()
            db.execute("UPDATE jobs SET processed=? WHERE id=?", (position, job["id"]))
            if previous and previous["ingested"] > discovery_started:
                # Another worker published from its catalog search while this one was processing.
                continue
            published_at = now()
            inserted = db.execute(
                "INSERT INTO observations VALUES(?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT DO NOTHING",
                (
                    observation_id,
                    job["field"],
                    job["version"],
                    acquired,
                    published_at.isoformat(),
                    imagery.VERSION,
                    acquisition,
                    revision,
                    json.dumps(scenes),
                    json.dumps(metrics),
                    json.dumps(bounds),
                    stored_raster,
                ),
            )
            if inserted.rowcount:
                observations_published += 1
                try:
                    acquired_dt = datetime.fromisoformat(acquired.replace("Z", "+00:00"))
                    latest_delay = max(0.0, round((published_at - acquired_dt).total_seconds(), 2))
                except ValueError:
                    pass
            if (
                inserted.rowcount
                and job["kind"] == "refresh"
                and not previous
                and acquired[:10] >= (now().date() - timedelta(days=7)).isoformat()
            ):
                detect_alert(
                    db, job, observation_id, acquired, artifacts=store_artifacts, alert_config=config,
                )

    with store.write() as db:
        if not renew_lease(db, job):
            return
        db.execute("UPDATE jobs SET state='complete',lease_until=NULL,error=NULL WHERE id=?", (job["id"],))
        if job["kind"] == "refresh":
            db.execute("UPDATE fields SET last_check=? WHERE id=?", (now().isoformat(), job["field"]))
        record_job_metrics(
            db,
            job,
            status="complete",
            discovery_ms=discovery_ms,
            processing_ms=processing_ms,
            raster_bytes=raster_bytes,
            scenes_count=scenes_count,
            observations_published=observations_published,
            discovery_delay_seconds=latest_delay,
        )


def fail_job(store, job, exc):
    """Apply exponential backoff or transition a repeatedly failing job to dead-letter 'failed'."""
    attempt = job["attempts"]
    next_state = "failed" if attempt >= MAX_ATTEMPTS else "queued"
    error_summary = f"{type(exc).__name__}: {str(exc)[:200]}"
    current = now()
    with store.write() as db:
        db.execute(
            """
            UPDATE jobs SET state=?,available=?,lease_until=NULL,error=? WHERE id=?
            AND state='running' AND attempts=? AND lease_until>?
            """,
            (
                next_state,
                (current + timedelta(minutes=2 ** attempt)).isoformat(),
                error_summary,
                job["id"],
                attempt,
                current.isoformat(),
            ),
        )
        if next_state == "failed":
            record_job_metrics(db, job, status="failed")
    return next_state


def serve(store, *, stop_event=None, poll_seconds=10, artifacts=None, alert_config=None):
    stop = stop_event or threading.Event()
    store_artifacts = artifacts or ArtifactStore.configured()
    config = alert_config or AlertConfig.from_env()
    while not stop.is_set():
        with store.write() as db:
            queue_followed(db)
        with store.write() as db:
            requeue_expired(db)
        with store.write() as db:
            job = claim(db)
        if not job:
            stop.wait(poll_seconds)
            continue
        try:
            run_job(store, job, artifacts=store_artifacts, alert_config=config)
        except Exception as exc:
            logger.error("Satellite job %s failed (%s)", job["id"], type(exc).__name__)
            fail_job(store, job, exc)


def main():
    logging.basicConfig(level=logging.INFO)
    store = MonitorStore.configured()
    if store is None:
        raise SystemExit("Configure FARM_MONITOR_DATABASE_URL or FARM_MONITOR_DB")
    stop_event = threading.Event()

    def _handle_signal(_signum, _frame):
        logger.info("Shutdown signal received; finishing active job before stopping")
        stop_event.set()

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)
    serve(store, stop_event=stop_event)


if __name__ == "__main__":
    main()
