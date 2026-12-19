"""Atomic local evaluation cost reservations and versioned result caching.

The ledger limits this runner, not an entire cloud account. One shared ledger must
be used by all paid evaluation workers. Unknown/failed requests retain their full
reservation until reviewed; they are never automatically refunded.
"""

from contextlib import contextmanager
from datetime import datetime, UTC
from decimal import Decimal, ROUND_CEILING
import json
from pathlib import Path
import sqlite3
from uuid import uuid4


class BudgetExceeded(RuntimeError):
    """No additional provider requests may be dispatched for this budget."""


def microdollars(value) -> int:
    """Round non-negative finite USD up to integer microdollars."""
    amount = Decimal(str(value))
    if not amount.is_finite() or amount < 0:
        raise ValueError("Cost must be finite and non-negative")
    return int((amount * 1_000_000).to_integral_value(rounding=ROUND_CEILING))


class BudgetLedger:
    """Serialize reservations across processes with SQLite write transactions."""

    def __init__(self, path, monthly_usd="90", clock=None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.path.touch(mode=0o600, exist_ok=True)
        self.path.chmod(0o600)
        self.monthly_limit = microdollars(monthly_usd)
        if not 0 < self.monthly_limit <= 90_000_000:
            raise ValueError("Monthly evaluation ceiling must be in (0, 90] USD")
        self.clock = clock or (lambda: datetime.now(UTC))
        with self._write() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS runs(id TEXT PRIMARY KEY, ceiling INTEGER NOT NULL);
                CREATE TABLE IF NOT EXISTS reservations(
                    id TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs(id),
                    month TEXT NOT NULL, amount INTEGER NOT NULL, state TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS cache(key TEXT PRIMARY KEY, value TEXT NOT NULL);
            """)

    @contextmanager
    def _write(self):
        db = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("BEGIN IMMEDIATE")
        try:
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    def begin_run(self, run_id: str, ceiling_usd="5") -> None:
        """Register a run budget; reusing an ID cannot increase its ceiling."""
        ceiling = microdollars(ceiling_usd)
        if not run_id or ceiling > self.monthly_limit:
            raise ValueError("Run ID and a ceiling no greater than the monthly limit are required")
        with self._write() as db:
            prior = db.execute("SELECT ceiling FROM runs WHERE id=?", (run_id,)).fetchone()
            if prior and prior[0] != ceiling:
                raise ValueError("A run's budget cannot be changed after registration")
            db.execute("INSERT OR IGNORE INTO runs VALUES(?,?)", (run_id, ceiling))

    def reserve(self, run_id: str, maximum_usd) -> str:
        """Reserve the upper-bound charge before dispatch, with no race window."""
        amount = microdollars(maximum_usd)
        month = self.clock().strftime("%Y-%m")
        with self._write() as db:
            run = db.execute("SELECT ceiling FROM runs WHERE id=?", (run_id,)).fetchone()
            if not run:
                raise ValueError("Register the run before reserving provider costs")
            if db.execute("SELECT 1 FROM reservations WHERE state='overrun' LIMIT 1").fetchone():
                raise BudgetExceeded("An overrun requires reconciliation before further calls")
            run_used = db.execute("SELECT COALESCE(SUM(amount),0) FROM reservations WHERE run_id=?", (run_id,)).fetchone()[0]
            month_used = db.execute("SELECT COALESCE(SUM(amount),0) FROM reservations WHERE month=?", (month,)).fetchone()[0]
            if run_used + amount > run[0] or month_used + amount > self.monthly_limit:
                raise BudgetExceeded("Evaluation budget exhausted; no provider call dispatched")
            ticket = uuid4().hex
            db.execute("INSERT INTO reservations VALUES(?,?,?,?,?)", (ticket, run_id, month, amount, "reserved"))
        return ticket

    def settle(self, ticket: str, actual_usd) -> None:
        """Record actual usage exactly once, including an unexpected overrun."""
        actual = microdollars(actual_usd)
        overrun = False
        with self._write() as db:
            row = db.execute("SELECT amount,state FROM reservations WHERE id=?", (ticket,)).fetchone()
            if not row or row[1] != "reserved":
                raise ValueError("Unknown or already settled reservation")
            overrun = actual > row[0]
            db.execute("UPDATE reservations SET amount=?,state=? WHERE id=?",
                       (actual, "overrun" if overrun else "settled", ticket))
        if overrun:
            raise BudgetExceeded("Actual charge exceeded its reserved bound; recorded for reconciliation")

    def cached(self, key: str):
        """Fetch an exact-version result; callers supply a full content hash key."""
        with self._write() as db:
            row = db.execute("SELECT value FROM cache WHERE key=?", (key,)).fetchone()
            return json.loads(row[0]) if row else None

    def cache(self, key: str, value) -> None:
        """Persist a successful raw response without credentials or input prompts."""
        with self._write() as db:
            db.execute("INSERT OR REPLACE INTO cache VALUES(?,?)", (key, json.dumps(value, allow_nan=False)))

    def summary(self, run_id: str) -> dict:
        """Report charged/pessimistically reserved cost and unresolved requests."""
        with self._write() as db:
            total, unresolved = db.execute(
                "SELECT COALESCE(SUM(amount),0),SUM(CASE WHEN state IN ('reserved','overrun') THEN 1 ELSE 0 END) "
                "FROM reservations WHERE run_id=?", (run_id,)).fetchone()
        return {"run_id": run_id, "charged_or_reserved_usd": total / 1_000_000,
                "unresolved_reservations": unresolved or 0}
