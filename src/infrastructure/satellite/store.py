"""Satellite metadata, raster snapshots, and a durable field-processing queue."""
import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Lock
from uuid import uuid4

SCHEMA = """
CREATE TABLE IF NOT EXISTS farms (
    id TEXT PRIMARY KEY, owner TEXT NOT NULL, name TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS fields (
    id TEXT PRIMARY KEY, farm TEXT NOT NULL REFERENCES farms(id) ON DELETE CASCADE,
    name TEXT NOT NULL, version INTEGER NOT NULL, following INTEGER NOT NULL,
    last_check TEXT
);
CREATE TABLE IF NOT EXISTS boundaries (
    field TEXT NOT NULL REFERENCES fields(id) ON DELETE CASCADE,
    version INTEGER NOT NULL, geometry TEXT NOT NULL, crs TEXT NOT NULL, area REAL NOT NULL,
    PRIMARY KEY(field, version)
);
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY, field TEXT NOT NULL REFERENCES fields(id) ON DELETE CASCADE,
    version INTEGER NOT NULL, start TEXT NOT NULL, "end" TEXT NOT NULL,
    kind TEXT NOT NULL, state TEXT NOT NULL DEFAULT 'queued',
    processed INTEGER NOT NULL DEFAULT 0, total INTEGER, attempts INTEGER NOT NULL DEFAULT 0,
    available TEXT NOT NULL, created TEXT NOT NULL, lease_until TEXT, error TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS active_jobs ON jobs(field, version, start, "end", kind)
    WHERE state IN ('queued','running');
CREATE TABLE IF NOT EXISTS observations (
    id TEXT PRIMARY KEY, field TEXT NOT NULL REFERENCES fields(id) ON DELETE CASCADE,
    version INTEGER NOT NULL, acquired TEXT NOT NULL, ingested TEXT NOT NULL,
    algorithm TEXT NOT NULL, acquisition TEXT NOT NULL, revision TEXT NOT NULL, scenes TEXT NOT NULL,
    metrics TEXT NOT NULL, bounds TEXT NOT NULL, raster BLOB NOT NULL,
    UNIQUE(field, version, acquisition, algorithm, revision)
);
CREATE INDEX IF NOT EXISTS field_history ON observations(field,version,acquired);
CREATE INDEX IF NOT EXISTS observation_revisions
    ON observations(field,version,acquisition,algorithm,ingested DESC,id DESC);
CREATE INDEX IF NOT EXISTS jobs_state_available ON jobs(state,available);
CREATE VIEW IF NOT EXISTS current_observations AS
SELECT o.* FROM observations o
WHERE o.id=(
    SELECT candidate.id FROM observations candidate
    WHERE candidate.field=o.field AND candidate.version=o.version
    AND candidate.acquisition=o.acquisition AND candidate.algorithm=o.algorithm
    ORDER BY candidate.ingested DESC,candidate.id DESC LIMIT 1
);
CREATE TABLE IF NOT EXISTS alerts (
    id TEXT PRIMARY KEY, field TEXT NOT NULL REFERENCES fields(id) ON DELETE CASCADE,
    version INTEGER NOT NULL, baseline TEXT NOT NULL, observation TEXT NOT NULL,
    created TEXT NOT NULL, metrics TEXT NOT NULL, feedback TEXT,
    shadow INTEGER NOT NULL DEFAULT 0,
    UNIQUE(field, version, observation)
);
CREATE TABLE IF NOT EXISTS field_events (
    id TEXT PRIMARY KEY, field TEXT NOT NULL REFERENCES fields(id) ON DELETE CASCADE,
    version INTEGER NOT NULL, event_type TEXT NOT NULL, event_date TEXT NOT NULL,
    notes TEXT NOT NULL DEFAULT '', created TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS field_events_lookup ON field_events(field, version, event_date);
CREATE TABLE IF NOT EXISTS job_metrics (
    job_id TEXT PRIMARY KEY REFERENCES jobs(id) ON DELETE CASCADE,
    field TEXT NOT NULL REFERENCES fields(id) ON DELETE CASCADE,
    farm TEXT NOT NULL REFERENCES farms(id) ON DELETE CASCADE,
    kind TEXT NOT NULL, status TEXT NOT NULL,
    discovery_ms INTEGER NOT NULL DEFAULT 0, processing_ms INTEGER NOT NULL DEFAULT 0,
    raster_bytes INTEGER NOT NULL DEFAULT 0, scenes_count INTEGER NOT NULL DEFAULT 0,
    observations_published INTEGER NOT NULL DEFAULT 0,
    discovery_delay_seconds REAL, created TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS job_metrics_farm ON job_metrics(farm, created DESC);
"""


def now():
    return datetime.now(UTC)


MAX_ATTEMPTS = 3
LEASE_DURATION = timedelta(minutes=10)


class MonitorConnection:
    def __init__(self, connection, postgres):
        self.connection = connection
        self.postgres = postgres

    def execute(self, statement, params=()):
        if self.postgres:
            # Shared statements use SQLite-style positional parameter markers.
            statement = statement.replace("?", "%s")
        return self.connection.execute(statement, params) if params else self.connection.execute(statement)

    def lock(self, table, *, skip_locked=False):
        if not self.postgres:
            return ""
        skip = " SKIP LOCKED" if skip_locked else ""
        return f" FOR UPDATE OF {table}{skip}"

    def usable(self, metric):
        if metric not in ("ndvi", "ndmi"):
            raise ValueError("Unknown satellite metric")
        if self.postgres:
            return f"(metrics::jsonb -> '{metric}' ->> 'usable') = 'true'"
        return f"json_extract(metrics,'$.{metric}.usable')=1"


class MonitorStore:
    def __init__(self, path=None, *, database_url=None):
        self.path = Path(path) if path else None
        self.database_url = database_url
        if not (self.path or self.database_url):
            raise ValueError("Configure a farm monitoring database")
        self._initialized = False
        self._init_lock = Lock()

    @classmethod
    def configured(cls):
        database_url = os.getenv("FARM_MONITOR_DATABASE_URL")
        path = os.getenv("FARM_MONITOR_DB")
        if database_url or path:
            return cls(path, database_url=database_url)
        return None

    def initialize(self, connection):
        with self._init_lock:
            if self._initialized:
                return
            if self.database_url:
                with connection.transaction():
                    connection.execute("SELECT pg_advisory_xact_lock(40921371)")
                    schema = SCHEMA.replace(" BLOB ", " BYTEA ").replace(
                        "CREATE VIEW IF NOT EXISTS", "CREATE OR REPLACE VIEW",
                    )
                    connection.execute(schema)
                    connection.execute("ALTER TABLE jobs ADD COLUMN IF NOT EXISTS error TEXT")
                    connection.execute("ALTER TABLE alerts ADD COLUMN IF NOT EXISTS shadow INTEGER NOT NULL DEFAULT 0")
                    connection.execute("CREATE INDEX IF NOT EXISTS jobs_lease ON jobs(state,lease_until)")
            else:
                connection.executescript(SCHEMA)
                connection.execute("BEGIN IMMEDIATE")
                try:
                    columns = {row["name"] for row in connection.execute("PRAGMA table_info(jobs)")}
                    if "lease_until" not in columns:
                        connection.execute("ALTER TABLE jobs ADD COLUMN lease_until TEXT")
                    if "error" not in columns:
                        connection.execute("ALTER TABLE jobs ADD COLUMN error TEXT")
                    alert_columns = {row["name"] for row in connection.execute("PRAGMA table_info(alerts)")}
                    if "shadow" not in alert_columns:
                        connection.execute("ALTER TABLE alerts ADD COLUMN shadow INTEGER NOT NULL DEFAULT 0")
                    connection.execute("CREATE INDEX IF NOT EXISTS jobs_lease ON jobs(state,lease_until)")
                except BaseException:
                    connection.rollback()
                    raise
                else:
                    connection.commit()
            self._initialized = True

    @contextmanager
    def connect(self):
        if self.database_url:
            import psycopg
            from psycopg.rows import dict_row

            connection = psycopg.connect(self.database_url, autocommit=True, row_factory=dict_row, connect_timeout=5)
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            connection = sqlite3.connect(self.path, timeout=15, isolation_level=None)
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys=ON")
        try:
            if not self.database_url and not self._initialized:
                connection.execute("PRAGMA journal_mode=WAL")
            self.initialize(connection)
            yield MonitorConnection(connection, bool(self.database_url))
        finally:
            connection.close()

    @contextmanager
    def write(self):
        with self.connect() as db:
            if db.postgres:
                with db.connection.transaction():
                    yield db
                return
            db.execute("BEGIN IMMEDIATE")
            try:
                yield db
            except BaseException:
                db.connection.rollback()
                raise
            else:
                db.connection.commit()



def field_for(db, owner, field_id, *, lock=False):
    return db.execute("""
        SELECT f.*, b.geometry, b.crs, b.area FROM fields f
        JOIN farms a ON a.id=f.farm
        JOIN boundaries b ON b.field=f.id AND b.version=f.version
        WHERE f.id=? AND a.owner=?
    """ + (db.lock("f") if lock else ""), (field_id, owner)).fetchone()


def enqueue(db, field, version, start, end, kind):
    created = now().isoformat()
    job = uuid4().hex
    result = db.execute("""
        INSERT INTO jobs(id,field,version,start,"end",kind,available,created)
        VALUES(?,?,?,?,?,?,?,?)
        ON CONFLICT(field,version,start,"end",kind) WHERE state IN ('queued','running') DO NOTHING
    """, (job, field, version, start, end, kind, created, created))
    if result.rowcount:
        return job
    return db.execute("""
        SELECT id FROM jobs WHERE field=? AND version=? AND start=? AND "end"=? AND kind=?
        AND state IN ('queued','running')
    """, (field, version, start, end, kind)).fetchone()["id"]


def queue_followed(db):
    if db.postgres and not db.execute(
        "SELECT pg_try_advisory_xact_lock(40921372) AS acquired"
    ).fetchone()["acquired"]:
        return
    current = now()
    cutoff = (current - timedelta(days=1)).isoformat()
    for field in db.execute("""
        SELECT f.id,f.version FROM fields f
        WHERE f.following=1 AND (f.last_check IS NULL OR f.last_check<?)
        AND NOT EXISTS (
            SELECT 1 FROM jobs j WHERE j.field=f.id AND j.version=f.version
            AND j.kind='refresh' AND (j.state IN ('queued','running') OR j.created>=?)
        )
    ORDER BY f.id LIMIT 100
    """ + db.lock("f", skip_locked=True), (cutoff, cutoff)).fetchall():
        enqueue(db, field["id"], field["version"], (current.date() - timedelta(days=14)).isoformat(),
                current.date().isoformat(), "refresh")


def requeue_expired(db):
    current = now().isoformat()
    db.execute("""
        UPDATE jobs
        SET state=CASE WHEN attempts>=? THEN 'failed' ELSE 'queued' END,lease_until=NULL,available=?
        WHERE state='running' AND (lease_until IS NULL OR lease_until<=?)
    """, (MAX_ATTEMPTS, current, current))


def claim(db):
    current = now()
    job = db.execute("""
        SELECT j.*, b.geometry,b.crs FROM jobs j
        JOIN fields f ON f.id=j.field AND f.version=j.version
        JOIN boundaries b ON b.field=j.field AND b.version=j.version
        WHERE j.state='queued' AND j.available<=? AND (j.kind='backfill' OR f.following=1)
        ORDER BY CASE j.kind WHEN 'refresh' THEN 0 ELSE 1 END,j.created,j.id LIMIT 1
    """ + db.lock("j", skip_locked=True), (current.isoformat(),)).fetchone()
    if job is None:
        return None
    lease_until = (current + LEASE_DURATION).isoformat()
    db.execute("UPDATE jobs SET state='running',attempts=attempts+1,processed=0,lease_until=? WHERE id=?",
               (lease_until, job["id"]))
    return {**dict(job), "state": "running", "attempts": job["attempts"] + 1, "lease_until": lease_until}


def renew_lease(db, job):
    """Lock in field-then-job order and fence writes from superseded worker attempts."""
    field = db.execute(
        "SELECT version,following FROM fields f WHERE id=?" + db.lock("f"), (job["field"],)
    ).fetchone()
    if not field or field["version"] != job["version"] or (job["kind"] == "refresh" and not field["following"]):
        return False
    current = now()
    updated = db.execute("""
        UPDATE jobs SET lease_until=? WHERE id=? AND state='running' AND attempts=? AND lease_until>?
    """, ((current + LEASE_DURATION).isoformat(), job["id"], job["attempts"], current.isoformat()))
    return bool(updated.rowcount)


def replay_job(db, owner, job_id):
    """Re-queue a failed dead-letter job for the active boundary version."""
    row = db.execute("""
        SELECT j.id, j.field, j.version, j.start, j."end", j.kind, j.state, f.version AS active_version
        FROM jobs j JOIN fields f ON f.id=j.field JOIN farms a ON a.id=f.farm
        WHERE j.id=? AND a.owner=?
    """ + db.lock("j"), (job_id, owner)).fetchone()
    if row is None:
        return None, "not_found"
    if row["state"] != "failed":
        return None, "not_failed"
    if row["version"] != row["active_version"]:
        return None, "superseded"
    existing = db.execute("""
        SELECT id FROM jobs WHERE field=? AND version=? AND start=? AND "end"=? AND kind=?
        AND state IN ('queued','running')
    """, (row["field"], row["version"], row["start"], row["end"], row["kind"])).fetchone()
    if existing:
        return existing["id"], "already_active"
    db.execute("""
        UPDATE jobs SET state='queued', attempts=0, processed=0, error=NULL, lease_until=NULL, available=?
        WHERE id=? AND state='failed'
    """, (now().isoformat(), job_id))
    return job_id, "requeued"


def record_job_metrics(
    db, job, *, status, discovery_ms=0, processing_ms=0, raster_bytes=0,
    scenes_count=0, observations_published=0, discovery_delay_seconds=None,
):
    """Persist tenant-safe operational telemetry for a processed or failed job."""
    field = db.execute("SELECT farm FROM fields WHERE id=?", (job["field"],)).fetchone()
    if not field:
        return
    db.execute("""
        INSERT INTO job_metrics (
            job_id, field, farm, kind, status, discovery_ms, processing_ms,
            raster_bytes, scenes_count, observations_published, discovery_delay_seconds, created
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
        ON CONFLICT(job_id) DO UPDATE SET
            status=excluded.status,
            discovery_ms=excluded.discovery_ms,
            processing_ms=excluded.processing_ms,
            raster_bytes=excluded.raster_bytes,
            scenes_count=excluded.scenes_count,
            observations_published=excluded.observations_published,
            discovery_delay_seconds=excluded.discovery_delay_seconds,
            created=excluded.created
    """, (
        job["id"], job["field"], field["farm"], job["kind"], status,
        int(discovery_ms), int(processing_ms), int(raster_bytes),
        int(scenes_count), int(observations_published),
        discovery_delay_seconds, now().isoformat(),
    ))


def observation_record(row):
    record = dict(row)
    for column in ("metrics", "bounds", "scenes"):
        record[column] = json.loads(record[column])
    record["status"] = "usable" if record["metrics"]["ndvi"]["usable"] else "insufficient_coverage"
    return record


OBSERVATION_COLUMNS = "id,field,version,acquired,ingested,algorithm,scenes,metrics,bounds"
