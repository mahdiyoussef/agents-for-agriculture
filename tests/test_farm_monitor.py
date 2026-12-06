import io
import os
from datetime import timedelta
from uuid import uuid4

import numpy as np
import pytest
from httpx import ASGITransport, AsyncClient

from src.api.app import create_app
from src.api.auth import issue_token
from src.api.settings import APISettings
from src.infrastructure.satellite import imagery, weather, worker
from src.infrastructure.satellite.migrate import migrate
from src.infrastructure.satellite.store import (
    MonitorStore, claim, enqueue, now, queue_followed, renew_lease, requeue_expired,
)

BOUNDARY = {"type": "Polygon", "coordinates": [[
    [-121.82, 38.52], [-121.818, 38.52], [-121.818, 38.522],
    [-121.82, 38.522], [-121.82, 38.52],
]]}


@pytest.fixture
def postgres_url():
    url = os.getenv("FARM_MONITOR_TEST_POSTGRES")
    if not url:
        pytest.skip("FARM_MONITOR_TEST_POSTGRES is not configured")
    import psycopg
    from psycopg import sql
    from psycopg.conninfo import make_conninfo

    schema = f"monitor_test_{uuid4().hex}"
    with psycopg.connect(url, autocommit=True) as connection:
        connection.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        try:
            yield make_conninfo(url, options=f"-c search_path={schema}")
        finally:
            connection.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
@pytest.mark.asyncio
async def test_field_worker_chat_and_access(backend, tmp_path, monkeypatch, request):
    monkeypatch.delenv("FARM_MONITOR_DATABASE_URL", raising=False)
    monkeypatch.setenv("FARM_MONITOR_DB", str(tmp_path / "farm.sqlite"))
    if backend == "postgres":
        monkeypatch.setenv("FARM_MONITOR_DATABASE_URL", request.getfixturevalue("postgres_url"))
    settings = APISettings(jwt_secret="test-key-that-is-longer-than-32-characters", require_auth=True)
    alice = {"Authorization": f"Bearer {issue_token('alice', 'user', settings)}"}
    bob = {"Authorization": f"Bearer {issue_token('bob', 'user', settings)}"}
    app = create_app(settings, validate_settings=False)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        farm = (await client.post("/farms", json={"name": "Pilot"}, headers=alice)).json()["id"]
        response = await client.post(f"/farms/{farm}/fields", headers=alice,
                                     json={"name": "West", "geometry": BOUNDARY, "following": False})
        assert response.status_code == 201, response.text
        field = response.json()["id"]
        assert (await client.get(f"/fields/{field}/observations", headers=bob)).status_code == 404

        first = (now().date() - timedelta(days=10)).isoformat()
        last = (now().date() - timedelta(days=2)).isoformat()
        body = {"start": first, "end": last}
        path_backfill = f"/fields/{field}/backfill"
        job_id = (await client.post(path_backfill, json=body, headers=alice)).json()["id"]
        assert (await client.post(path_backfill, json=body, headers=alice)).json()["id"] == job_id

        def item(day, nir):
            assets = {key: {"href": key, "value": value} for key, value in {
                "scl": 4, "nir": nir, "red": .15, "green": .15, "blue": .1, "nir08": .4, "swir16": .2,
            }.items()}
            return {"id": day, "properties": {"datetime": f"{day}T18:00:00Z"}, "assets": assets}

        monkeypatch.setattr(imagery, "discover", lambda *_: {"old": [item(first, .45)], "new": [item(last, .3)]})
        monkeypatch.setattr(imagery, "read_band", lambda asset, grid, categorical=False: np.full(
            (grid["height"], grid["width"]), asset["value"], dtype="float32"
        ))
        store = MonitorStore.configured()
        with store.write() as db:
            job = claim(db)
        worker.run_job(store, job)
        assert (await client.get(f"/jobs/{job_id}", headers=alice)).json()["state"] == "complete"
        assert (await client.get(f"/jobs/{job_id}", headers=bob)).status_code == 404
        items = (await client.get(f"/fields/{field}/observations", headers=alice)).json()["items"]
        assert len(items) == 2
        after, before = (item["id"] for item in items)
        image_path = f"/fields/{field}/observations/{after}/image"
        assert (await client.get(image_path, headers=bob)).status_code == 404
        assert (await client.get(image_path, headers=alice)).content.startswith(b"\x89PNG")
        change = await client.get(f"/fields/{field}/comparison", params={"before": before, "after": after}, headers=alice)
        assert change.json()["ndvi_change"]["median"] < -.15
        answer = await client.post(f"/farms/{farm}/chat", headers=alice,
                                   json={"field_id": field, "question": "What changed in the last 4 weeks?"})
        assert [card["id"] for card in answer.json()["evidence"]] == [before, after]
        assert "-0.17" in answer.json()["answer"]
        monkeypatch.setattr(weather, "historical_precipitation", lambda *args: {
            "precipitation_mm": 5.5, "source": "Test weather", "source_url": weather.SOURCE,
        })
        follow_up = await client.post(f"/farms/{farm}/chat", headers=alice, json={
            "field_id": field, "question": "What about moisture?",
            "previous": answer.json()["context"], "include_weather": True,
        })
        assert follow_up.json()["layer"] == "ndmi"
        assert follow_up.json()["context"] == answer.json()["context"]
        assert follow_up.json()["weather"]["precipitation_mm"] == 5.5
        await client.patch(f"/fields/{field}", headers=alice, json={"following": True})
        today = now().date().isoformat()
        monkeypatch.setattr(imagery, "discover", lambda *_: {"latest": [item(today, .28)]})
        with store.write() as db:
            queue_followed(db)
            refresh = claim(db)
        assert refresh["kind"] == "refresh"
        worker.run_job(store, refresh)
        worker.run_job(store, refresh)
        alerts = (await client.get(f"/farms/{farm}/alerts", headers=alice)).json()
        assert len(alerts) == 1
        assert alerts[0]["baseline"] == before
        assert (await client.get(f"/farms/{farm}/alerts", headers=bob)).status_code == 404
        feedback = await client.post(f"/farms/{farm}/alerts/{alerts[0]['id']}/feedback",
                                     headers=alice, json={"useful": True})
        assert feedback.status_code == 204
        assert (await client.patch(f"/fields/{field}", headers=alice, json={"geometry": BOUNDARY})).json()["version"] == 2
        assert (await client.get(image_path, headers=alice)).status_code == 404
        assert (await client.delete(f"/farms/{farm}", headers=alice)).status_code == 204
        assert (await client.get(f"/jobs/{job_id}", headers=alice)).status_code == 404


def test_compare_excludes_disjoint_masks():
    import io

    def raster(values):
        storage = io.BytesIO()
        np.savez_compressed(storage, ndvi=np.array(values))
        return storage.getvalue()

    result, delta = imagery.compare(raster([[.5, np.nan, .8]]), raster([[.3, .4, np.nan]]), 3)
    assert not result["usable"]
    assert result["valid_pixels"] == 1
    np.testing.assert_allclose(delta, [[-.2, np.nan, np.nan]], equal_nan=True)



def test_postgres_migration_and_stale_worker_fencing(tmp_path, postgres_url):
    source = MonitorStore(tmp_path / "pilot.sqlite")
    target = MonitorStore(database_url=postgres_url)
    with source.write() as db:
        db.execute("INSERT INTO farms VALUES(?,?,?)", ("farm", "owner", "Test farm"))
        db.execute("INSERT INTO fields VALUES(?,?,?,?,?,NULL)", ("field", "farm", "West", 1, 1))
        db.execute("INSERT INTO boundaries VALUES(?,?,?,?,?)", ("field", 1, "{}", "EPSG:32610", 2.1))
        enqueue(db, "field", 1, "2026-01-01", "2026-01-02", "backfill")
        enqueue(db, "field", 1, "2026-01-03", "2026-01-04", "backfill")
        interrupted = claim(db)
        db.execute("INSERT INTO observations VALUES(?,?,?,?,?,?,?,?,?,?,?,?)", (
            "original-observation", "field", 1, "2026-01-01T12:00:00Z", "2026-01-02T00:00:00Z",
            "version", "acquisition", "revision", "[]", "{}", "{}", b"raster snapshot",
        ))
    counts = migrate(source.path, target)
    assert counts["jobs"] == 2 and counts["observations"] == 1
    with target.connect() as db:
        migrated = db.execute("SELECT id,raster FROM current_observations").fetchone()
        assert migrated == {"id": "original-observation", "raster": b"raster snapshot"}
    with pytest.raises(ValueError, match="already contains data"):
        migrate(source.path, target)

    # Leave the first transaction open to exercise real SKIP LOCKED behavior.
    with target.write() as db1:
        first = claim(db1)
        with target.write() as db2:
            second = claim(db2)
        assert first["id"] != second["id"]
    assert interrupted["id"] == first["id"]
    with target.write() as db:
        db.execute("UPDATE jobs SET lease_until=? WHERE id=?", ("2000-01-01", first["id"]))
        requeue_expired(db)
        replacement = claim(db)
        assert replacement["id"] == first["id"]
        assert replacement["attempts"] == first["attempts"] + 1
        assert not renew_lease(db, first)
        assert renew_lease(db, replacement)


def _write_geotiff(path, array, transform, crs, *, nodata=0, dtype="uint16", scale=1.0, offset=0.0):
    import rasterio

    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=array.shape[0],
        width=array.shape[1],
        count=1,
        dtype=dtype,
        crs=crs,
        transform=transform,
        nodata=nodata,
    ) as dst:
        dst.write(array.astype(dtype), 1)
        dst.scales = (scale,)
        dst.offsets = (offset,)


def test_geotiff_warped_vrt_scaling_offset_and_nodata(tmp_path, monkeypatch):
    import rasterio
    from rasterio.warp import transform_geom

    _, crs, _ = imagery.validate_boundary(BOUNDARY)
    projected = transform_geom("EPSG:4326", crs, BOUNDARY)
    grid10 = imagery.make_grid(projected, crs, 10)
    h10, w10 = grid10["height"], grid10["width"]
    grid20 = imagery.make_grid(projected, crs, 20)
    h20, w20 = grid20["height"], grid20["width"]

    # Sentinel-2 PB04.00 scaling: reflectance = DN * 0.0001 - 0.1
    # nir=0.45 -> DN 5500, red=0.15 -> DN 2500 => NDVI = 0.50
    # nir08=0.40 -> DN 5000, swir16=0.20 -> DN 3000 => NDMI = 0.3333...
    paths = {
        "scl": tmp_path / "scl.tif",
        "nir": tmp_path / "nir.tif",
        "red": tmp_path / "red.tif",
        "green": tmp_path / "green.tif",
        "blue": tmp_path / "blue.tif",
        "nir08": tmp_path / "nir08.tif",
        "swir16": tmp_path / "swir16.tif",
    }
    _write_geotiff(paths["scl"], np.full((h20, w20), 4, dtype="uint8"), grid20["transform"], crs, dtype="uint8")
    _write_geotiff(paths["nir"], np.full((h10, w10), 5500), grid10["transform"], crs, scale=0.0001, offset=-0.1)
    _write_geotiff(paths["red"], np.full((h10, w10), 2500), grid10["transform"], crs, scale=0.0001, offset=-0.1)
    _write_geotiff(paths["green"], np.full((h10, w10), 2200), grid10["transform"], crs, scale=0.0001, offset=-0.1)
    _write_geotiff(paths["blue"], np.full((h10, w10), 1800), grid10["transform"], crs, scale=0.0001, offset=-0.1)
    _write_geotiff(paths["nir08"], np.full((h20, w20), 5000), grid20["transform"], crs, scale=0.0001, offset=-0.1)
    _write_geotiff(paths["swir16"], np.full((h20, w20), 3000), grid20["transform"], crs, scale=0.0001, offset=-0.1)

    def local_read_band(asset, grid, categorical=False):
        with rasterio.open(asset["href"]) as src:
            return imagery.read_band_from_dataset(src, asset, grid, categorical=categorical)

    monkeypatch.setattr(imagery, "read_band", local_read_band)
    item = {
        "id": "S2A_LOCAL_01",
        "properties": {"datetime": "2026-10-01T18:00:00Z", "eo:cloud_cover": 5},
        "assets": {k: {"href": str(v)} for k, v in paths.items()},
    }
    metrics, bounds, raster = imagery.process(BOUNDARY, crs, [item])
    assert metrics["ndvi"]["usable"] is True
    assert metrics["ndvi"]["median"] == pytest.approx(0.5, abs=1e-3)
    assert metrics["ndmi"]["usable"] is True
    assert metrics["ndmi"]["median"] == pytest.approx(1 / 3, abs=1e-3)
    assert metrics["ndvi"]["mask_version"] == imagery.DEFAULT_MASK_CONFIG.version
    assert metrics["ndvi"]["grid"]["crs"] == crs
    assert len(bounds["ndvi"]) == 4
    png = imagery.map_preview(raster, "ndvi")
    assert png.startswith(b"\x89PNG")


def test_scl_cloud_masking_dilation_and_tile_seam(tmp_path, monkeypatch):
    import rasterio
    from rasterio.warp import transform_geom

    _, crs, _ = imagery.validate_boundary(BOUNDARY)
    projected = transform_geom("EPSG:4326", crs, BOUNDARY)
    grid10 = imagery.make_grid(projected, crs, 10)
    h10, w10 = grid10["height"], grid10["width"]
    grid20 = imagery.make_grid(projected, crs, 20)
    h20, w20 = grid20["height"], grid20["width"]

    # Tile A: lower cloud cover overall, cloud (SCL=9) on left half, clear (SCL=4) on right half
    scl_a = np.full((h10, w10), 4, dtype="uint8")
    scl_a[:, : w10 // 2] = 9
    nir_a = np.full((h10, w10), 6000)  # DN 6000 -> 0.50 with offset -0.1 => NDVI=(0.5-0.1)/(0.5+0.1)=0.667
    red_a = np.full((h10, w10), 2000)

    # Tile B: clear everywhere, lower NIR (0.30 -> NDVI=0.50), fills the cloud+dilated west half
    scl_b = np.full((h10, w10), 4, dtype="uint8")
    nir_b = np.full((h10, w10), 4000)
    red_b = np.full((h10, w10), 2000)

    def make_assets(prefix, scl_arr, nir_arr, red_arr):
        p = {}
        for name, arr, dt in [("scl", scl_arr, "uint8"), ("nir", nir_arr, "uint16"), ("red", red_arr, "uint16")]:
            path = tmp_path / f"{prefix}_{name}.tif"
            _write_geotiff(
                path, arr, grid10["transform"], crs, dtype=dt,
                scale=1.0 if dt == "uint8" else 0.0001,
                offset=0.0 if dt == "uint8" else -0.1,
            )
            p[name] = {"href": str(path)}
        for name in ("green", "blue"):
            path = tmp_path / f"{prefix}_{name}.tif"
            _write_geotiff(path, np.full((h10, w10), 2000), grid10["transform"], crs, scale=0.0001, offset=-0.1)
            p[name] = {"href": str(path)}
        for name, val in (("nir08", 4000), ("swir16", 2500)):
            path = tmp_path / f"{prefix}_{name}.tif"
            _write_geotiff(path, np.full((h20, w20), val), grid20["transform"], crs, scale=0.0001, offset=-0.1)
            p[name] = {"href": str(path)}
        return p

    def local_read_band(asset, grid, categorical=False):
        with rasterio.open(asset["href"]) as src:
            return imagery.read_band_from_dataset(src, asset, grid, categorical=categorical)

    monkeypatch.setattr(imagery, "read_band", local_read_band)
    item_a = {"id": "tile_a", "properties": {"datetime": "2026-10-05T18:00:00Z", "eo:cloud_cover": 10},
              "assets": make_assets("a", scl_a, nir_a, red_a)}
    item_b = {"id": "tile_b", "properties": {"datetime": "2026-10-05T18:00:00Z", "eo:cloud_cover": 30},
              "assets": make_assets("b", scl_b, nir_b, red_b)}

    # Single-tile A with 1-px dilation masks left half + 1 extra column, resulting in <70% coverage
    metrics_a, _, _ = imagery.process(BOUNDARY, crs, [item_a], mask_config=imagery.MaskConfig(dilate_cloud_pixels=1))
    assert not metrics_a["ndvi"]["usable"]
    assert metrics_a["ndvi"]["coverage"] < 0.6

    # Multi-tile seam fills missing cloud+dilated pixels from Tile B deterministically -> 100% coverage
    metrics_ab, _, raster_ab = imagery.process(
        BOUNDARY, crs, [item_a, item_b], mask_config=imagery.MaskConfig(dilate_cloud_pixels=1),
    )
    assert metrics_ab["ndvi"]["usable"] is True
    assert metrics_ab["ndvi"]["coverage"] == pytest.approx(1.0)
    with np.load(io.BytesIO(raster_ab)) as data:
        ndvi = data["ndvi"]
        # Column at w10 // 2 was adjacent to cloud in Tile A, so dilation forced it to use Tile B (NDVI = 0.50)
        seam_col = ndvi[:, w10 // 2]
        assert np.nanmedian(seam_col) == pytest.approx(0.5, abs=1e-2)
        # Far east column came from Tile A (NDVI ~ 0.667)
        assert np.nanmedian(ndvi[:, -2]) > 0.60


def test_parcel_geometry_assessment_flags_narrow_and_small():
    normal = imagery.assess_parcel_geometry(BOUNDARY)
    assert normal["flags"] == []
    assert normal["eligible_pixels"]["ndvi"] >= imagery.MIN_PIXELS
    assert normal["eligible_pixels"]["ndmi"] >= imagery.MIN_PIXELS

    # Narrow 15m x 400m strip
    narrow = {"type": "Polygon", "coordinates": [[
        [-121.8200, 38.5200], [-121.81984, 38.5200], [-121.81984, 38.5236],
        [-121.8200, 38.5236], [-121.8200, 38.5200],
    ]]}
    narrow_info = imagery.assess_parcel_geometry(narrow)
    assert "narrow_parcel" in narrow_info["flags"]
    assert narrow_info["warnings"]

    # Tiny 20m x 20m parcel (< 0.5 ha and < 9 pixels)
    tiny = {"type": "Polygon", "coordinates": [[
        [-121.8200, 38.5200], [-121.8198, 38.5200], [-121.8198, 38.52018],
        [-121.8200, 38.52018], [-121.8200, 38.5200],
    ]]}
    tiny_info = imagery.assess_parcel_geometry(tiny)
    assert "small_parcel" in tiny_info["flags"]
    assert "insufficient_ndmi_pixels" in tiny_info["flags"]


@pytest.mark.asyncio
async def test_chat_ambiguity_diagnosis_visual_reconciliation_and_tools(tmp_path, monkeypatch):
    from src.api.providers import BedrockProvider, Generation
    from src.application.services import FieldMonitorTools, verify_visual_context

    monkeypatch.delenv("FARM_MONITOR_DATABASE_URL", raising=False)
    monkeypatch.setenv("FARM_MONITOR_DB", str(tmp_path / "chat.sqlite"))
    settings = APISettings(
        jwt_secret="test-key-that-is-longer-than-32-characters",
        require_auth=True,
        provider="bedrock",
    )
    alice = {"Authorization": f"Bearer {issue_token('alice', 'user', settings)}"}
    app = create_app(settings, validate_settings=False)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        farm = (await client.post("/farms", json={"name": "North Valley"}, headers=alice)).json()["id"]
        other_farm = (await client.post("/farms", json={"name": "South Valley"}, headers=alice)).json()["id"]
        preview = await client.post("/fields/preview", json={"geometry": BOUNDARY}, headers=alice)
        assert preview.status_code == 200
        assert preview.json()["flags"] == []

        field = (await client.post(f"/farms/{farm}/fields", headers=alice,
                                    json={"name": "Alfalfa-1", "geometry": BOUNDARY, "following": False})).json()["id"]

        # Seed a single stale observation where the NORTH half has clearly lower NDVI than the SOUTH half
        stale_day = (now().date() - timedelta(days=30)).isoformat()
        store = MonitorStore.configured()
        assets = {key: {"href": key, "value": value} for key, value in {
            "scl": 4, "nir": .45, "red": .15, "green": .15, "blue": .1, "nir08": .4, "swir16": .2,
        }.items()}
        item = {"id": "stale_1", "properties": {"datetime": f"{stale_day}T18:00:00Z"}, "assets": assets}
        monkeypatch.setattr(imagery, "discover", lambda *_: {"acq1": [item]})

        def split_band(asset, grid, categorical=False):
            arr = np.full((grid["height"], grid["width"]), asset["value"], dtype="float32")
            if asset["href"] == "nir":
                arr[: grid["height"] // 2, :] = 0.22  # North half lower NDVI
            return arr

        monkeypatch.setattr(imagery, "read_band", split_band)
        with store.write() as db:
            job_id = enqueue(db, field, 1, stale_day, stale_day, "backfill")
            job = claim(db)
        worker.run_job(store, job)

        # Visual reconciliation: if Bedrock returns SOUTH (unsupported), claim is omitted; NORTH is kept
        with store.connect() as db:
            row = db.execute("SELECT * FROM observations WHERE field=?", (field,)).fetchone()
        monkeypatch.setattr(
            BedrockProvider, "__init__", lambda self, *a, **kw: None,
        )
        monkeypatch.setattr(
            BedrockProvider, "generate", lambda self, *a, **kw: Generation("SOUTH", "mock", "bedrock"),
        )
        assert verify_visual_context(settings, "Where is it low?", dict(row), "ndvi") is None

        monkeypatch.setattr(
            BedrockProvider, "generate", lambda self, *a, **kw: Generation("NORTH", "mock", "bedrock"),
        )
        verified_note = verify_visual_context(settings, "Where is it low?", dict(row), "ndvi")
        assert "north side" in verified_note.lower()

        # Cross-farm denial
        cross = await client.post(
            f"/farms/{other_farm}/chat",
            headers=alice,
            json={"field_id": field, "question": "What changed?"},
        )
        assert cross.status_code == 404

        # Date ambiguity
        ambig = await client.post(
            f"/farms/{farm}/chat",
            headers=alice,
            json={"field_id": field, "question": f"What happened on {stale_day}?"},
        )
        assert "start and end dates" in ambig.json()["answer"]

        # Definitive diagnosis request + single stale observation + verified viewing note
        diag = await client.post(
            f"/farms/{farm}/chat",
            headers=alice,
            json={
                "field_id": field,
                "start": stale_day,
                "end": now().date().isoformat(),
                "question": "Can you confirm the disease and which fungicide to use? What changed?",
            },
        )
        body = diag.json()
        assert "cannot provide a definitive agronomic diagnosis" in body["answer"].lower()
        assert "insufficient history" in body["answer"].lower()
        assert "more than 21 days old" in body["answer"]
        assert "north side" in (body["viewing_note"] or "").lower()
        assert body["evidence"][0]["map_url"].startswith(f"/fields/{field}/observations/")
        assert "get_field_summary" in body["tools_used"]

        # Streaming SSE endpoint
        stream_resp = await client.post(
            f"/farms/{farm}/chat/stream",
            headers=alice,
            json={
                "field_id": field,
                "start": stale_day,
                "end": now().date().isoformat(),
                "question": "Summarize vegetation.",
            },
        )
        assert stream_resp.status_code == 200
        assert "event: delta" in stream_resp.text
        assert "event: evidence" in stream_resp.text

        # Direct typed tool calls
        tools = FieldMonitorTools(store, "alice", farm, field, stale_day, now().date().isoformat())
        series = tools.execute("get_index_series", {"metric": "ndvi"})
        assert len(series["series"]) == 1
        assert series["series"][0]["usable"] is True


@pytest.mark.asyncio
async def test_worker_retry_dead_letter_replay_events_and_telemetry(tmp_path, monkeypatch):
    monkeypatch.delenv("FARM_MONITOR_DATABASE_URL", raising=False)
    monkeypatch.setenv("FARM_MONITOR_DB", str(tmp_path / "ops.sqlite"))
    settings = APISettings(jwt_secret="test-key-that-is-longer-than-32-characters", require_auth=True)
    alice = {"Authorization": f"Bearer {issue_token('alice', 'user', settings)}"}
    app = create_app(settings, validate_settings=False)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        farm = (await client.post("/farms", json={"name": "Ops Farm"}, headers=alice)).json()["id"]
        field = (await client.post(f"/farms/{farm}/fields", headers=alice,
                                    json={"name": "East", "geometry": BOUNDARY, "following": True})).json()["id"]

        obs_info = (await client.get(f"/fields/{field}/observations", headers=alice)).json()
        assert obs_info["field_status"] == "pending_backfill"
        job_id = obs_info["latest_job"]["id"]

        store = MonitorStore.configured()
        # Simulate transient failures until dead-lettered at MAX_ATTEMPTS
        for attempt in range(1, 4):
            with store.write() as db:
                db.execute("UPDATE jobs SET available=? WHERE id=?", ("2000-01-01", job_id))
                job = claim(db)
            assert job["attempts"] == attempt
            state = worker.fail_job(store, job, RuntimeError("STAC catalog 503"))
            expected = "failed" if attempt == 3 else "queued"
            assert state == expected

        failed_job = (await client.get(f"/jobs/{job_id}", headers=alice)).json()
        assert failed_job["state"] == "failed"
        assert "RuntimeError" in failed_job["error"]
        assert (await client.get(f"/fields/{field}/observations", headers=alice)).json()["field_status"] == "failed"

        # Replay dead-lettered job
        replay = await client.post(f"/jobs/{job_id}/replay", headers=alice)
        assert replay.status_code == 202
        assert replay.json()["id"] == job_id

        day1 = (now().date() - timedelta(days=12)).isoformat()
        day2 = (now().date() - timedelta(days=6)).isoformat()
        day3 = now().date().isoformat()

        def make_item(day, nir):
            assets = {key: {"href": key, "value": value} for key, value in {
                "scl": 4, "nir": nir, "red": .15, "green": .15, "blue": .1, "nir08": .4, "swir16": .2,
            }.items()}
            return {"id": day, "properties": {"datetime": f"{day}T18:00:00Z"}, "assets": assets}

        monkeypatch.setattr(imagery, "discover", lambda *_: {"d1": [make_item(day1, .45)], "d2": [make_item(day2, .30)]})
        monkeypatch.setattr(imagery, "read_band", lambda asset, grid, categorical=False: np.full(
            (grid["height"], grid["width"]), asset["value"], dtype="float32"
        ))
        with store.write() as db:
            replayed = claim(db)
        worker.run_job(store, replayed)

        # Log a harvest event and run refresh showing decline -> alert annotates harvest_logged
        ev_resp = await client.post(
            f"/fields/{field}/events",
            headers=alice,
            json={"event_type": "harvest", "event_date": day2, "notes": "First cut"},
        )
        assert ev_resp.status_code == 201
        assert len((await client.get(f"/fields/{field}/events", headers=alice)).json()) == 1

        monkeypatch.setattr(imagery, "discover", lambda *_: {"d3": [make_item(day3, .28)]})
        with store.write() as db:
            queue_followed(db)
            refresh = claim(db)
        worker.run_job(store, refresh)

        alerts = (await client.get(f"/farms/{farm}/alerts", headers=alice)).json()
        assert len(alerts) == 1
        assert alerts[0]["metrics"]["harvest_logged"] is True
        assert alerts[0]["metrics"]["management_logs"] == "recorded"
        assert alerts[0]["metrics"]["patches"]["affected_area_ha"] > 0
        assert "harvest" in alerts[0]["metrics"]["trigger_reason"].lower()

        telemetry = (await client.get(f"/farms/{farm}/telemetry", headers=alice)).json()
        assert telemetry["completed_jobs"] >= 2
        assert telemetry["stored_observations"] == 3
        assert telemetry["total_raster_bytes"] > 0

        # Boundary update creates v2 and history lists both versions
        await client.patch(f"/fields/{field}", headers=alice, json={"geometry": BOUNDARY})
        boundaries = (await client.get(f"/fields/{field}/boundaries", headers=alice)).json()
        assert [b["version"] for b in boundaries] == [2, 1]

        # Pause following cancels refresh jobs
        with store.write() as db:
            refresh_id = enqueue(db, field, 2, day2, day3, "refresh")
        await client.patch(f"/fields/{field}", headers=alice, json={"following": False})
        assert (await client.get(f"/jobs/{refresh_id}", headers=alice)).json()["state"] == "cancelled"


class _FakeS3Client:
    def __init__(self):
        self.objects = {}

    def put_object(self, Bucket, Key, Body, **kwargs):
        self.objects[(Bucket, Key)] = (Body, kwargs)

    def get_object(self, Bucket, Key):
        return {"Body": io.BytesIO(self.objects[(Bucket, Key)][0])}

    def list_objects_v2(self, Bucket, Prefix, ContinuationToken=None):
        contents = [{"Key": key} for (b, key) in sorted(self.objects) if b == Bucket and key.startswith(Prefix)]
        return {"Contents": contents, "IsTruncated": False}

    def delete_objects(self, Bucket, Delete):
        for item in Delete["Objects"]:
            self.objects.pop((Bucket, item["Key"]), None)


@pytest.mark.asyncio
async def test_s3_artifact_store_shadow_alerts_evaluation_and_backfill_cap(tmp_path, monkeypatch):
    from src.infrastructure.satellite.artifacts import ArtifactStore

    fake_s3 = _FakeS3Client()
    artifacts = ArtifactStore(bucket="pilot-private-bucket", prefix="pilot", s3_client=fake_s3)
    monkeypatch.setattr(ArtifactStore, "configured", classmethod(lambda cls: artifacts))
    monkeypatch.setenv("FARM_MONITOR_ALERT_SHADOW_MODE", "true")
    monkeypatch.setenv("FARM_MONITOR_MAX_ACTIVE_BACKFILLS", "1")
    monkeypatch.delenv("FARM_MONITOR_DATABASE_URL", raising=False)
    monkeypatch.setenv("FARM_MONITOR_DB", str(tmp_path / "s3_shadow.sqlite"))

    settings = APISettings(jwt_secret="test-key-that-is-longer-than-32-characters", require_auth=True)
    alice = {"Authorization": f"Bearer {issue_token('alice', 'user', settings)}"}
    app = create_app(settings, validate_settings=False)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        farm = (await client.post("/farms", json={"name": "S3 Farm"}, headers=alice)).json()["id"]
        field = (await client.post(f"/farms/{farm}/fields", headers=alice,
                                    json={"name": "South", "geometry": BOUNDARY, "following": False})).json()["id"]

        d1 = (now().date() - timedelta(days=15)).isoformat()
        d2 = (now().date() - timedelta(days=8)).isoformat()
        d3 = now().date().isoformat()

        # Backfill cap allows 1 active job per farm and rejects a different concurrent window with 429
        first_job = await client.post(f"/fields/{field}/backfill", json={"start": d1, "end": d2}, headers=alice)
        assert first_job.status_code == 202
        capped = await client.post(f"/fields/{field}/backfill", json={"start": d2, "end": d3}, headers=alice)
        assert capped.status_code == 429

        def make_item(day, nir):
            assets = {key: {"href": key, "value": value} for key, value in {
                "scl": 4, "nir": nir, "red": .15, "green": .15, "blue": .1, "nir08": .4, "swir16": .2,
            }.items()}
            return {"id": day, "properties": {"datetime": f"{day}T18:00:00Z"}, "assets": assets}

        monkeypatch.setattr(imagery, "discover", lambda *_: {"d1": [make_item(d1, .48)], "d2": [make_item(d2, .30)]})
        monkeypatch.setattr(imagery, "read_band", lambda asset, grid, categorical=False: np.full(
            (grid["height"], grid["width"]), asset["value"], dtype="float32"
        ))
        store = MonitorStore.configured()
        with store.write() as db:
            job = claim(db)
        worker.run_job(store, job, artifacts=artifacts)
        assert len(fake_s3.objects) == 2

        # Image endpoint reads raster transparently from S3 pointer
        items = (await client.get(f"/fields/{field}/observations", headers=alice)).json()["items"]
        img = await client.get(f"/fields/{field}/observations/{items[0]['id']}/image?layer=ndvi", headers=alice)
        assert img.content.startswith(b"\x89PNG")

        # Enable following and process refresh -> shadow alert is hidden by default, visible with include_shadow=true
        await client.patch(f"/fields/{field}", headers=alice, json={"following": True})
        monkeypatch.setattr(imagery, "discover", lambda *_: {"d3": [make_item(d3, .28)]})
        with store.write() as db:
            queue_followed(db)
            refresh = claim(db)
        worker.run_job(store, refresh, artifacts=artifacts)

        assert (await client.get(f"/farms/{farm}/alerts", headers=alice)).json() == []
        shadow_alerts = (await client.get(f"/farms/{farm}/alerts?include_shadow=true", headers=alice)).json()
        assert len(shadow_alerts) == 1
        assert shadow_alerts[0]["shadow"] is True

        # Submit useful feedback and check alert evaluation metrics
        await client.post(
            f"/farms/{farm}/alerts/{shadow_alerts[0]['id']}/feedback",
            headers=alice,
            json={"useful": True},
        )
        evaluation = (await client.get(f"/farms/{farm}/alerts/evaluation", headers=alice)).json()
        assert evaluation["total_alerts"] == 1
        assert evaluation["shadow_alerts"] == 1
        assert evaluation["reviewed_count"] == 1
        assert evaluation["useful_rate"] == 1.0
        assert evaluation["wilson_ci_95"] is not None
        assert evaluation["recommended_mode"] == "shadow"  # <5 reviewed alerts keeps shadow gate

        # Farm deletion removes derived S3 artifacts
        assert len(fake_s3.objects) >= 2
        assert (await client.delete(f"/farms/{farm}", headers=alice)).status_code == 204
        assert len(fake_s3.objects) == 0


def test_bedrock_tool_calling_grounding_and_curated_eval(monkeypatch):
    from eval.farm_monitor_eval import run_curated_evaluation
    from src.api.providers import BedrockFieldChatAdapter, BedrockProvider, ToolSpec
    from src.application.services import verify_narrative_grounding

    # Bedrock Converse multi-turn tool calling
    class _FakeBedrockClient:
        def __init__(self):
            self.calls = 0

        def converse(self, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return {
                    "stopReason": "tool_use",
                    "output": {"message": {"role": "assistant", "content": [{
                        "toolUse": {"toolUseId": "t1", "name": "get_field_summary", "input": {}}
                    }]}},
                }
            return {
                "stopReason": "end_turn",
                "output": {"message": {"role": "assistant", "content": [
                    {"text": "Median NDVI was 0.50 on 2026-10-01."}
                ]}},
            }

    provider = BedrockProvider.__new__(BedrockProvider)
    provider.model_id = "anthropic.test"
    provider.guardrail_id = ""
    provider.guardrail_version = "DRAFT"
    provider.client = _FakeBedrockClient()
    adapter = BedrockFieldChatAdapter(provider)

    spec = (ToolSpec("get_field_summary", "Summary", {"type": "object", "properties": {}}),)
    gen = adapter.generate_with_tools(
        "How is the field?",
        "Use tools.",
        spec,
        lambda name, args: {"median": 0.50, "date": "2026-10-01"},
    )
    assert "0.50" in gen.answer

    evidence_payload = {"evidence": [{"acquired": "2026-10-01T18:00:00Z", "metrics": {"ndvi": {"median": 0.50}}}]}
    assert verify_narrative_grounding("Median NDVI was 0.50 on 2026-10-01.", evidence_payload) is True
    assert verify_narrative_grounding("Median NDVI was 0.89 on 2026-10-01.", evidence_payload) is False
    assert verify_narrative_grounding("Median NDVI was 0.50 on 2026-09-15.", evidence_payload) is False

    report = run_curated_evaluation()
    assert report["all_passed"] is True


