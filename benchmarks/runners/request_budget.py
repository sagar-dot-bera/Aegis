"""Persistent Phase 2 quota and checkpoint ledger (one database per pilot)."""

import json
import sqlite3
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

CAPS = {"smoke": 10, "routing": 80, "privacy": 30, "latency": 20, "consistency": 20}
PILOT_LIMIT = 160


class BudgetStop(Exception):
    """The pilot must stop without issuing another generation request."""


class WaitForWindow(Exception):
    def __init__(self, seconds):
        self.seconds = seconds


def pacific_day(timestamp):
    # US Pacific midnight, including daylight time, without needing tzdata on Windows.
    utc = datetime.fromtimestamp(timestamp, UTC)
    march = datetime(utc.year, 3, 8, 10, tzinfo=UTC)
    november = datetime(utc.year, 11, 1, 9, tzinfo=UTC)
    start = march + timedelta(days=(6 - march.weekday()) % 7)
    end = november + timedelta(days=(6 - november.weekday()) % 7)
    return (utc - timedelta(hours=7 if start <= utc < end else 8)).date().isoformat()


@dataclass(frozen=True)
class Limits:
    daily: int
    rpm: int
    tpm: int

    def __post_init__(self):
        if any(
            type(value) is not int or value < 1
            for value in (self.daily, self.rpm, self.tpm)
        ):
            raise ValueError("Positive project limits are required")


class RequestBudget:
    def __init__(self, path, *, run_limit, clock=time.time, run_start=None):
        if type(run_limit) is not int or not 1 <= run_limit <= PILOT_LIMIT:
            raise ValueError("Per-run limit must be in 1..160")
        self.clock = clock
        self.started = clock() if run_start is None else run_start
        self.run_limit = run_limit
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS attempts (
                id INTEGER PRIMARY KEY, result_id TEXT NOT NULL, stage TEXT NOT NULL,
                model TEXT NOT NULL, started REAL NOT NULL, day TEXT NOT NULL,
                tokens INTEGER NOT NULL, state TEXT NOT NULL DEFAULT 'pending',
                status INTEGER, usage TEXT, latency_ms REAL, retry_not_before REAL,
                payload_id TEXT
            );
            CREATE INDEX IF NOT EXISTS attempts_result ON attempts(result_id);
            CREATE TABLE IF NOT EXISTS results (
                id TEXT PRIMARY KEY, data TEXT NOT NULL
            );
        """)
        columns = {
            row["name"] for row in self.db.execute("PRAGMA table_info(attempts)")
        }
        if "retry_not_before" not in columns:
            self.db.execute("ALTER TABLE attempts ADD COLUMN retry_not_before REAL")
        if "payload_id" not in columns:
            self.db.execute("ALTER TABLE attempts ADD COLUMN payload_id TEXT")

    def close(self):
        self.db.close()

    @contextmanager
    def _transaction(self):
        self.db.execute("BEGIN IMMEDIATE")
        with self.db:
            yield

    def reserve(
        self, result_id, stage, model, tokens, limits, max_attempts, *, payload_id=None
    ):
        if tokens < 1 or tokens > limits.tpm:
            raise BudgetStop("Request token reservation exceeds the per-minute limit")
        now = self.clock()
        day = pacific_day(now)
        with self._transaction():
            history = list(
                self.db.execute(
                    "SELECT state, day, retry_not_before, payload_id FROM attempts WHERE result_id=? ORDER BY id",
                    (result_id,),
                )
            )
            if self.get(result_id) is not None:
                raise BudgetStop("Result already checkpointed")
            if history:
                latest = history[-1]
                if latest["state"] not in {"retryable", "quota"}:
                    raise BudgetStop(
                        "Previous request is terminal or ambiguous; not repeating"
                    )
                if latest["state"] == "quota" and latest["day"] == day:
                    raise BudgetStop(
                        "Provider quota rejection is latched until Pacific midnight"
                    )
                if len(history) >= max_attempts:
                    raise BudgetStop("Per-request retries exhausted")
                if (
                    latest["state"] == "retryable"
                    and latest["payload_id"] != payload_id
                ):
                    raise BudgetStop(
                        "A retry would change the approved provider payload"
                    )
                if latest["retry_not_before"] and latest["retry_not_before"] > now:
                    remaining = latest["retry_not_before"] - now
                    if remaining > 60:
                        raise BudgetStop(
                            "Provider retry window exceeds this session's wait limit"
                        )
                    raise WaitForWindow(remaining)
            rows = list(
                self.db.execute(
                    "SELECT stage, model, started, day, tokens, state FROM attempts"
                )
            )
            if (
                len(rows) >= PILOT_LIMIT
                or sum(r["stage"] == stage for r in rows) >= CAPS[stage]
            ):
                raise BudgetStop("Pilot or experiment allocation exhausted")
            if sum(r["started"] >= self.started for r in rows) >= self.run_limit:
                raise BudgetStop("Run allocation exhausted")
            if sum(r["day"] == day for r in rows) >= limits.daily:
                raise BudgetStop("Local daily attempt allocation exhausted")
            if any(r["day"] == day and r["state"] == "quota" for r in rows):
                raise BudgetStop(
                    "Provider quota rejection is latched until Pacific midnight"
                )
            # One request at a time across processes. A stale pending row keeps
            # its original ID blocked even after the execution timeout.
            if any(r["state"] == "pending" and r["started"] > now - 180 for r in rows):
                raise BudgetStop("Another attempt is in flight or recently lost")
            recent = [r for r in rows if r["started"] > now - 60]
            if (
                len(recent) >= limits.rpm
                or sum(r["tokens"] for r in recent) + tokens > limits.tpm
            ):
                raise WaitForWindow(min(r["started"] for r in recent) + 60 - now + 0.01)
            cursor = self.db.execute(
                "INSERT INTO attempts(result_id,stage,model,started,day,tokens,payload_id) VALUES(?,?,?,?,?,?,?)",
                (result_id, stage, model, now, day, tokens, payload_id),
            )
            return cursor.lastrowid

    def finish(
        self,
        attempt,
        state,
        status,
        usage,
        latency_ms,
        *,
        cooldown_seconds=0,
        checkpoint=None,
    ):
        with self.db:
            self.db.execute(
                "UPDATE attempts SET state=?,status=?,usage=?,latency_ms=?,retry_not_before=? WHERE id=? AND state='pending'",
                (
                    state,
                    status,
                    json.dumps(usage),
                    latency_ms,
                    self.clock() + cooldown_seconds,
                    attempt,
                ),
            )
            if checkpoint is not None:
                result_id, record = checkpoint
                self.db.execute(
                    "INSERT INTO results VALUES (?,?)",
                    (result_id, json.dumps(record, allow_nan=False)),
                )

    def get(self, result_id):
        row = self.db.execute(
            "SELECT data FROM results WHERE id=?", (result_id,)
        ).fetchone()
        return json.loads(row[0]) if row else None

    def save(self, result_id, record):
        with self.db:
            self.db.execute(
                "INSERT INTO results VALUES (?,?)",
                (result_id, json.dumps(record, allow_nan=False)),
            )

    def attempts(self, result_id=None):
        if result_id is None:
            rows = self.db.execute("SELECT * FROM attempts ORDER BY id")
        else:
            rows = self.db.execute(
                "SELECT * FROM attempts WHERE result_id=? ORDER BY id", (result_id,)
            )
        return [
            dict(row) | {"usage": json.loads(row["usage"] or "null")} for row in rows
        ]

    def results(self):
        return [
            json.loads(row[0])
            for row in self.db.execute("SELECT data FROM results ORDER BY id")
        ]
