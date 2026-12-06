"""Copy a stopped SQLite farm monitor into an empty PostgreSQL database."""
import argparse
import sqlite3
from contextlib import closing
from pathlib import Path

from .store import MonitorStore, now

TABLES = {
    "farms": "id,owner,name",
    "fields": "id,farm,name,version,following,last_check",
    "boundaries": "field,version,geometry,crs,area",
    "jobs": 'id,field,version,start,"end",kind,state,processed,total,attempts,available,created',
    "observations": "id,field,version,acquired,ingested,algorithm,acquisition,revision,scenes,metrics,bounds,raster",
    "alerts": "id,field,version,baseline,observation,created,metrics,feedback",
}
OPTIONAL_TABLES = {
    "field_events": "id,field,version,event_type,event_date,notes,created",
    "job_metrics": "job_id,field,farm,kind,status,discovery_ms,processing_ms,raster_bytes,scenes_count,observations_published,discovery_delay_seconds,created",
}


def migrate(source_path, target):
    if not target.database_url:
        raise ValueError("The migration target must be PostgreSQL")
    source_url = Path(source_path).resolve().as_uri() + "?mode=ro"
    counts = {}
    with closing(sqlite3.connect(source_url, uri=True)) as source, target.write() as destination:
        source.execute("BEGIN")
        destination.execute(
            "LOCK TABLE farms,fields,boundaries,jobs,observations,alerts,field_events,job_metrics IN EXCLUSIVE MODE"
        )
        existing_tables = {
            row[0] for row in source.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        all_tables = {**TABLES, **{k: v for k, v in OPTIONAL_TABLES.items() if k in existing_tables}}
        if any(destination.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone() for table in all_tables):
            raise ValueError("The target farm-monitor database already contains data")
        for table, columns in all_tables.items():
            markers = ",".join("?" for _ in columns.split(","))
            count = 0
            for row in source.execute(f"SELECT {columns} FROM {table}"):
                destination.execute(f"INSERT INTO {table} ({columns}) VALUES ({markers})", row)
                count += 1
            counts[table] = count
        destination.execute("""
            UPDATE jobs SET state='queued',processed=0,attempts=0,available=? WHERE state='running'
        """, (now().isoformat(),))
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="Path to the SQLite pilot database")
    args = parser.parse_args()
    store = MonitorStore.configured()
    if store is None or not store.database_url:
        parser.error("Set FARM_MONITOR_DATABASE_URL to the empty target database")
    counts = migrate(args.source, store)
    print(", ".join(f"{table}={count}" for table, count in counts.items()))


if __name__ == "__main__":
    main()
