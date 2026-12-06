"""Durable outbound-attempt records with no request or provider content."""

import asyncio
import sqlite3
from pathlib import Path
from uuid import UUID


class SqliteAudit:
    def __init__(self, path: Path, retention_days: int | None = None) -> None:
        if retention_days is not None and retention_days < 1:
            raise ValueError("Retention must be at least one day")
        self._path = path
        self._retention_days = retention_days

    def initialize(self) -> None:
        with sqlite3.connect(self._path, timeout=5) as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS audit_events ("
                "id INTEGER PRIMARY KEY, created_at TEXT NOT NULL DEFAULT "
                "(strftime('%Y-%m-%dT%H:%M:%fZ','now')), "
                "request_id TEXT NOT NULL, event TEXT NOT NULL)"
            )

    async def record(self, request_id: str, event: str) -> None:
        if event not in {
            "outbound_attempt",
            "outbound_success",
            "outbound_failure",
            "outbound_cancelled",
            "routing_lowest_cost",
            "routing_classifier",
            "routing_fallback",
        }:
            raise ValueError("Unsupported audit event")
        validated_id = str(UUID(request_id))
        await asyncio.to_thread(self._record, validated_id, event)

    def _record(self, request_id: str, event: str) -> None:
        with sqlite3.connect(self._path, timeout=5) as connection:
            connection.execute(
                "INSERT INTO audit_events (request_id, event) VALUES (?, ?)",
                (request_id, event),
            )
            if self._retention_days is not None:
                connection.execute(
                    "DELETE FROM audit_events WHERE created_at < "
                    "strftime('%Y-%m-%dT%H:%M:%fZ','now', ?)",
                    (f"-{self._retention_days} days",),
                )
