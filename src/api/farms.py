"""Authenticated pilot endpoints for satellite farm monitoring."""

import json
import logging
import os
from datetime import date, timedelta
from pathlib import Path
from typing import Literal
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from src.application.services import (
    FarmMonitoringService,
    FieldChatService,
    ServiceNotFoundError,
    ServicePayloadTooLargeError,
    ServiceValidationError,
    build_evidence_card,
    classify_field_status,
    parse_date_range,
    validate_boundary_payload,
)
from src.infrastructure.satellite import imagery
from src.infrastructure.satellite.artifacts import ArtifactStore
from src.infrastructure.satellite.store import (
    OBSERVATION_COLUMNS,
    MonitorStore,
    enqueue,
    field_for,
    now,
    observation_record,
)

logger = logging.getLogger(__name__)
WEB = Path(__file__).with_name("farm_web")
PRIVATE = {"Cache-Control": "private, no-store"}
Layer = Literal["rgb", "ndvi", "ndmi"]


class FarmInput(BaseModel):
    name: str = Field(min_length=1, max_length=100)


class BoundaryPreviewInput(BaseModel):
    geometry: dict


class FieldInput(FarmInput):
    geometry: dict
    following: bool = True


class FieldUpdate(BaseModel):
    geometry: dict | None = None
    following: bool | None = None


class DateRange(BaseModel):
    start: date | None = None
    end: date | None = None


class ChatInput(DateRange):
    previous: DateRange | None = None
    previous_metric: Literal["ndvi", "ndmi"] | None = None
    include_weather: bool = False
    question: str = Field(max_length=4000)
    field_id: str = Field(max_length=64)


class Feedback(BaseModel):
    useful: bool
    notes: str = Field(default="", max_length=1000)


class FieldEventInput(BaseModel):
    event_type: Literal["planting", "harvest", "irrigation", "scouting", "other"]
    event_date: date
    notes: str = Field(default="", max_length=500)


def date_range(payload, default_days):
    try:
        return parse_date_range(payload.start, payload.end, default_days)
    except ServiceValidationError as exc:
        raise HTTPException(422, str(exc)) from exc


def boundary(geometry):
    try:
        geometry_json, crs, area, _ = validate_boundary_payload(geometry)
        return geometry_json, crs, area
    except ServicePayloadTooLargeError as exc:
        raise HTTPException(413, str(exc)) from exc
    except ServiceValidationError as exc:
        raise HTTPException(422, str(exc)) from exc


def require_row(row):
    if row is None:
        raise HTTPException(404, "Resource not found")
    return row


def field_record(row):
    result = dict(row)
    result["geometry"] = json.loads(result["geometry"])
    result["following"] = bool(result["following"])
    return result


def observation(db, field, observation_id):
    return require_row(
        db.execute(
            "SELECT * FROM observations WHERE field=? AND version=? AND id=?",
            (field["id"], field["version"], observation_id),
        ).fetchone()
    )


def comparison(old, new, metric="ndvi", artifacts: ArtifactStore | None = None):
    if old["id"] == new["id"] or old["acquired"] >= new["acquired"] or old["algorithm"] != new["algorithm"]:
        raise HTTPException(
            422,
            "Choose distinct observations in chronological order from the same processing version",
        )
    store_artifacts = artifacts or ArtifactStore.configured()
    old_metrics = json.loads(old["metrics"])[metric]
    stats, values = imagery.compare(
        store_artifacts.get_raster(old["raster"]),
        store_artifacts.get_raster(new["raster"]),
        old_metrics["eligible_pixels"],
        metric,
    )
    return stats, values


def _handle_service_call(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except ServiceNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ServicePayloadTooLargeError as exc:
        raise HTTPException(413, str(exc)) from exc
    except ServiceValidationError as exc:
        raise HTTPException(422, str(exc)) from exc


def build_router(store: MonitorStore, auth, settings):
    router = APIRouter()
    user_dependency = Depends(auth)
    artifacts = ArtifactStore.configured()
    monitor_service = FarmMonitoringService(store, artifacts=artifacts)
    chat_service = FieldChatService(store, settings, artifacts=artifacts)

    @router.get("/farm-monitor", include_in_schema=False)
    def workspace():
        return FileResponse(WEB / "index.html")

    @router.get("/farm-monitor/{asset}", include_in_schema=False)
    def static_asset(asset: Literal["app.js", "style.css"]):
        return FileResponse(WEB / asset)

    @router.post("/fields/preview")
    def preview_boundary(body: BoundaryPreviewInput, user=user_dependency):
        return _handle_service_call(monitor_service.preview_boundary, body.geometry)

    @router.post("/farms", status_code=201)
    def create_farm(body: FarmInput, user=user_dependency):
        farm_id = uuid4().hex
        with store.write() as db:
            db.execute("INSERT INTO farms VALUES(?,?,?)", (farm_id, user["sub"], body.name))
        return {"id": farm_id, "name": body.name}

    @router.get("/farms")
    def list_farms(user=user_dependency):
        with store.connect() as db:
            return [
                dict(row)
                for row in db.execute("SELECT id,name FROM farms WHERE owner=? ORDER BY name", (user["sub"],))
            ]

    @router.get("/farms/{farm_id}/fields")
    def fields(farm_id: str, user=user_dependency):
        with store.connect() as db:
            require_row(db.execute("SELECT 1 FROM farms WHERE id=? AND owner=?", (farm_id, user["sub"])).fetchone())
            ids = db.execute("SELECT id FROM fields WHERE farm=? ORDER BY name", (farm_id,)).fetchall()
            return [field_record(field_for(db, user["sub"], row["id"])) for row in ids]

    @router.post("/farms/{farm_id}/fields", status_code=201)
    def create_field(farm_id: str, body: FieldInput, user=user_dependency):
        geometry, crs, area, assessment = _handle_service_call(validate_boundary_payload, body.geometry)
        field_id = uuid4().hex
        with store.write() as db:
            require_row(
                db.execute(
                    "SELECT 1 FROM farms a WHERE id=? AND owner=?" + db.lock("a"),
                    (farm_id, user["sub"]),
                ).fetchone()
            )
            db.execute(
                "INSERT INTO fields VALUES(?,?,?,?,?,NULL)",
                (field_id, farm_id, body.name, 1, int(body.following)),
            )
            db.execute("INSERT INTO boundaries VALUES(?,?,?,?,?)", (field_id, 1, geometry, crs, area))
            job = None
            if body.following:
                job = enqueue(db, field_id, 1, *date_range(DateRange(), 365), "backfill")
            return {
                **field_record(field_for(db, user["sub"], field_id)),
                "job_id": job,
                "parcel_flags": assessment["flags"],
                "warnings": assessment["warnings"],
            }

    @router.patch("/fields/{field_id}")
    def update_field(field_id: str, body: FieldUpdate, user=user_dependency):
        with store.write() as db:
            field = require_row(field_for(db, user["sub"], field_id, lock=True))
            version = field["version"]
            following = field["following"] if body.following is None else int(body.following)
            assessment = None
            if body.geometry is not None:
                geometry, crs, area, assessment = _handle_service_call(validate_boundary_payload, body.geometry)
                version += 1
                db.execute("INSERT INTO boundaries VALUES(?,?,?,?,?)", (field_id, version, geometry, crs, area))
                db.execute(
                    "UPDATE jobs SET state='cancelled',lease_until=NULL WHERE field=? AND state IN ('queued','running')",
                    (field_id,),
                )
            db.execute(
                """UPDATE fields SET version=?,following=?,
                   last_check=CASE WHEN version=? THEN last_check ELSE NULL END WHERE id=?""",
                (version, following, version, field_id),
            )
            if not following:
                db.execute(
                    """UPDATE jobs SET state='cancelled',lease_until=NULL WHERE field=? AND kind='refresh'
                       AND state IN ('queued','running')""",
                    (field_id,),
                )
            job = None
            if following and (version != field["version"] or not field["following"]):
                job = enqueue(db, field_id, version, *date_range(DateRange(), 365), "backfill")
            result = {**field_record(field_for(db, user["sub"], field_id)), "job_id": job}
            if assessment is not None:
                result["parcel_flags"] = assessment["flags"]
                result["warnings"] = assessment["warnings"]
            return result

    @router.get("/fields/{field_id}/boundaries")
    def list_boundaries(field_id: str, user=user_dependency):
        return _handle_service_call(monitor_service.list_boundaries, user["sub"], field_id)

    @router.delete("/farms/{farm_id}", status_code=204, response_class=Response, response_model=None)
    def delete_farm(farm_id: str, user=user_dependency):
        _handle_service_call(monitor_service.delete_farm, user["sub"], farm_id)

    @router.post("/fields/{field_id}/backfill", status_code=202)
    def backfill(field_id: str, body: DateRange, user=user_dependency):
        begin, finish = date_range(body, 365)
        max_active = max(1, int(os.getenv("FARM_MONITOR_MAX_ACTIVE_BACKFILLS", "10")))
        with store.write() as db:
            field = require_row(field_for(db, user["sub"], field_id, lock=True))
            existing = db.execute(
                """
                SELECT id FROM jobs WHERE field=? AND version=? AND start=? AND "end"=? AND kind='backfill'
                AND state IN ('queued','running')
                """,
                (field_id, field["version"], begin, finish),
            ).fetchone()
            if existing:
                return {"id": existing["id"]}
            active_count = db.execute(
                """
                SELECT COUNT(*) AS count FROM jobs j JOIN fields f ON f.id=j.field
                WHERE f.farm=? AND j.kind='backfill' AND j.state IN ('queued','running')
                """,
                (field["farm"],),
            ).fetchone()["count"]
            if active_count >= max_active:
                raise HTTPException(429, "Active backfill limit reached for this farm")
            return {"id": enqueue(db, field_id, field["version"], begin, finish, "backfill")}

    @router.get("/jobs/{job_id}")
    def job_status(job_id: str, user=user_dependency):
        with store.connect() as db:
            return dict(
                require_row(
                    db.execute(
                        """
                        SELECT j.id,j.field,j.version,j.start,j."end",j.kind,j.state,j.processed,
                               j.total,j.attempts,j.available,j.created,j.error
                        FROM jobs j JOIN fields f ON f.id=j.field JOIN farms a ON a.id=f.farm
                        WHERE j.id=? AND a.owner=?
                        """,
                        (job_id, user["sub"]),
                    ).fetchone()
                )
            )

    @router.post("/jobs/{job_id}/replay", status_code=202)
    def replay_failed_job(job_id: str, user=user_dependency):
        return _handle_service_call(monitor_service.replay_failed_job, user["sub"], job_id)

    @router.get("/fields/{field_id}/observations")
    @router.get("/fields/{field_id}/timeseries")
    def observations(
        field_id: str,
        start: date | None = None,
        end: date | None = None,
        limit: int = Query(100, ge=1, le=100),
        offset: int = Query(0, ge=0),
        user=user_dependency,
    ):
        begin, finish = date_range(DateRange(start=start, end=end), 365)
        with store.connect() as db:
            field = require_row(field_for(db, user["sub"], field_id))
            records = db.execute(
                f"""
                SELECT {OBSERVATION_COLUMNS} FROM current_observations WHERE field=? AND version=?
                AND substr(acquired,1,10) BETWEEN ? AND ? ORDER BY acquired DESC,id DESC LIMIT ? OFFSET ?
                """,
                (field_id, field["version"], begin, finish, limit + 1, offset),
            ).fetchall()
            latest = db.execute(
                f"""
                SELECT max(acquired) AS last_usable FROM current_observations WHERE field=? AND version=?
                AND {db.usable("ndvi")}
                """,
                (field_id, field["version"]),
            ).fetchone()["last_usable"]
            last_job = db.execute(
                """
                SELECT id,state,processed,total,error FROM jobs WHERE field=? AND version=?
                ORDER BY created DESC LIMIT 1
                """,
                (field_id, field["version"]),
            ).fetchone()
        stale = bool(latest and date.fromisoformat(latest[:10]) < now().date() - timedelta(days=21))
        items = [build_evidence_card(dict(row), "ndvi") for row in records[:limit]]
        job_dict = dict(last_job) if last_job else None
        return {
            "items": items,
            "next_offset": offset + limit if len(records) > limit else None,
            "last_usable": latest,
            "stale": stale,
            "field_status": classify_field_status(items, latest, stale, job_dict),
            "last_check": field["last_check"],
            "latest_job": job_dict,
        }

    @router.get("/fields/{field_id}/observations/{observation_id}/image")
    def image(field_id: str, observation_id: str, layer: Layer = "rgb", user=user_dependency):
        with store.connect() as db:
            row = observation(db, require_row(field_for(db, user["sub"], field_id)), observation_id)
        content = imagery.map_preview(artifacts.get_raster(row["raster"]), layer)
        return Response(content, media_type="image/png", headers=PRIVATE)

    @router.get("/fields/{field_id}/comparison")
    def compare(
        field_id: str,
        before: str,
        after: str,
        metric: Literal["ndvi", "ndmi"] = "ndvi",
        format: Literal["json", "png"] = "json",
        user=user_dependency,
    ):
        with store.connect() as db:
            field = require_row(field_for(db, user["sub"], field_id))
            old, new = (observation(db, field, item) for item in (before, after))
        metrics, values = comparison(old, new, metric, artifacts=artifacts)
        if format == "png":
            return Response(
                imagery.map_preview(artifacts.get_raster(new["raster"]), "change", values),
                media_type="image/png",
                headers=PRIVATE,
            )
        resolution_m = json.loads(old["metrics"])[metric].get("resolution_m", 10 if metric == "ndvi" else 20)
        patches = imagery.analyze_change_patches(values, resolution_m=resolution_m, threshold=-0.10)
        return {
            "before": build_evidence_card(dict(old), metric),
            "after": build_evidence_card(dict(new), metric),
            "ndvi_change": metrics,
            "metric": metric,
            "change": metrics,
            "patches": patches,
        }

    @router.post("/fields/{field_id}/events", status_code=201)
    def create_event(field_id: str, body: FieldEventInput, user=user_dependency):
        return _handle_service_call(
            monitor_service.create_field_event,
            user["sub"],
            field_id,
            body.event_type,
            body.event_date,
            body.notes,
        )

    @router.get("/fields/{field_id}/events")
    def list_events(field_id: str, user=user_dependency):
        return _handle_service_call(monitor_service.list_field_events, user["sub"], field_id)

    @router.get("/farms/{farm_id}/alerts")
    def alerts(farm_id: str, include_shadow: bool = False, user=user_dependency):
        with store.connect() as db:
            require_row(db.execute("SELECT 1 FROM farms WHERE id=? AND owner=?", (farm_id, user["sub"])).fetchone())
            shadow_clause = "" if include_shadow else "AND a.shadow=0"
            rows = db.execute(
                f"""
                SELECT a.* FROM alerts a JOIN fields f ON f.id=a.field AND f.version=a.version
                WHERE f.farm=? {shadow_clause} ORDER BY a.created DESC LIMIT 100
                """,
                (farm_id,),
            ).fetchall()
        return [
            {
                **dict(row),
                "shadow": bool(row["shadow"]),
                "metrics": json.loads(row["metrics"]),
                "feedback": json.loads(row["feedback"]) if row["feedback"] else None,
            }
            for row in rows
        ]

    @router.get("/farms/{farm_id}/alerts/evaluation")
    def alert_evaluation(farm_id: str, user=user_dependency):
        return _handle_service_call(monitor_service.get_alert_evaluation, user["sub"], farm_id)

    @router.post("/farms/{farm_id}/alerts/{alert_id}/feedback", status_code=204, response_class=Response, response_model=None)
    def feedback(farm_id: str, alert_id: str, body: Feedback, user=user_dependency):
        with store.write() as db:
            result = db.execute(
                """
                UPDATE alerts SET feedback=? WHERE id=? AND field IN (
                    SELECT f.id FROM fields f JOIN farms a ON f.farm=a.id WHERE a.id=? AND a.owner=?
                )
                """,
                (body.model_dump_json(), alert_id, farm_id, user["sub"]),
            )
            if not result.rowcount:
                raise HTTPException(404, "Resource not found")

    @router.get("/farms/{farm_id}/telemetry")
    def telemetry(farm_id: str, user=user_dependency):
        return _handle_service_call(monitor_service.get_farm_telemetry, user["sub"], farm_id)

    @router.post("/farms/{farm_id}/chat")
    def chat(farm_id: str, body: ChatInput, user=user_dependency):
        return _handle_service_call(
            chat_service.answer,
            farm_id=farm_id,
            owner=user["sub"],
            field_id=body.field_id,
            question=body.question,
            start=body.start,
            end=body.end,
            previous_start=body.previous.start if body.previous else None,
            previous_end=body.previous.end if body.previous else None,
            previous_metric=body.previous_metric,
            include_weather=body.include_weather,
        )

    @router.post("/farms/{farm_id}/chat/stream")
    def chat_stream(farm_id: str, body: ChatInput, user=user_dependency):
        # Validate access and question synchronously before starting the SSE stream.
        initial = _handle_service_call(
            chat_service.answer,
            farm_id=farm_id,
            owner=user["sub"],
            field_id=body.field_id,
            question=body.question,
            start=body.start,
            end=body.end,
            previous_start=body.previous.start if body.previous else None,
            previous_end=body.previous.end if body.previous else None,
            previous_metric=body.previous_metric,
            include_weather=body.include_weather,
        )

        adapter = chat_service._select_adapter()

        def event_stream():
            yield f"event: status\ndata: {json.dumps({'stage': 'complete'})}\n\n"
            traces = [{"tool": name} for name in initial.get("tools_used", [])]
            narrative = " ".join(part for part in (initial["answer"], initial.get("viewing_note")) if part)
            for event in adapter.stream_response(narrative, tool_traces=traces, metadata=initial):
                yield f"event: {event.event}\ndata: {json.dumps(event.data)}\n\n"
            yield f"event: done\ndata: {json.dumps({'ok': True})}\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream", headers=PRIVATE)

    return router
