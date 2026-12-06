import asyncio
import sqlite3
from pathlib import Path
from uuid import uuid4

import pytest

from aegis.adapters.detection import PatternDetector
from aegis.adapters.sqlite_audit import SqliteAudit
from aegis.adapters.vault import MemoryVault
from aegis.application.guarded_execution import GuardedExecutor
from aegis.application.privacy import (
    PrivacyError,
    PrivacyProcessor,
    Rule,
    combine_rules,
)
from aegis.domain.contracts import (
    InferenceRequest,
    InferenceResponse,
    Message,
    PrivacyAction,
    RequestContext,
)


def test_sqlite_audit_contains_only_fixed_metadata(tmp_path: Path) -> None:
    async def run() -> None:
        path = tmp_path / "audit.sqlite"
        audit = SqliteAudit(path)
        audit.initialize()
        request_id = str(uuid4())
        await audit.record(request_id, "outbound_attempt")
        with sqlite3.connect(path) as connection:
            assert connection.execute(
                "SELECT request_id, event FROM audit_events"
            ).fetchall() == [(request_id, "outbound_attempt")]
        with pytest.raises(ValueError):
            await audit.record(request_id, "secret text")

    asyncio.run(run())


def test_audit_retention_removes_only_expired_events(tmp_path: Path) -> None:
    async def run() -> None:
        path = tmp_path / "audit.sqlite"
        audit = SqliteAudit(path, retention_days=30)
        audit.initialize()
        old_id = str(uuid4())
        current_id = str(uuid4())
        with sqlite3.connect(path) as connection:
            connection.execute(
                "INSERT INTO audit_events (request_id, event, created_at) VALUES (?, ?, ?)",
                (old_id, "outbound_attempt", "2000-01-01T00:00:00.000Z"),
            )
        await audit.record(current_id, "outbound_attempt")
        with sqlite3.connect(path) as connection:
            assert connection.execute(
                "SELECT request_id FROM audit_events"
            ).fetchall() == [(current_id,)]

    asyncio.run(run())


def test_audit_failure_prevents_outbound_call_for_both_modes() -> None:
    class BrokenAudit:
        async def record(self, request_id, event):
            raise OSError("secret error")

    class Provider:
        calls = 0

        async def infer(self, request):
            self.calls += 1
            return InferenceResponse("m", "ok")

        async def stream(self, request):
            self.calls += 1
            yield

    async def run() -> None:
        vault = MemoryVault()
        executor = GuardedExecutor(
            PrivacyProcessor((PatternDetector(),), vault), vault, BrokenAudit()
        )
        provider = Provider()
        policy = combine_rules(
            (Rule(PrivacyAction.REDACT, frozenset({"approved"})),), frozenset()
        )
        context = RequestContext(str(uuid4()), "app")
        for streaming in (False, True):
            request = InferenceRequest(
                "m", (Message("user", "alice@example.com"),), streaming
            )
            with pytest.raises(PrivacyError, match="Audit recording failed") as raised:
                if streaming:
                    _ = [
                        event
                        async for event in executor.stream(
                            context, request, policy, "approved", provider
                        )
                    ]
                else:
                    await executor.execute(
                        context, request, policy, "approved", provider
                    )
            assert raised.value.__suppress_context__
        assert provider.calls == 0

    asyncio.run(run())


def test_provider_failure_records_fixed_outcome(tmp_path: Path) -> None:
    class Provider:
        async def infer(self, request):
            raise RuntimeError("sensitive provider error")

    async def run() -> None:
        path = tmp_path / "audit.sqlite"
        audit = SqliteAudit(path)
        audit.initialize()
        vault = MemoryVault()
        executor = GuardedExecutor(
            PrivacyProcessor((PatternDetector(),), vault), vault, audit
        )
        policy = combine_rules(
            (Rule(PrivacyAction.REDACT, frozenset({"approved"})),), frozenset()
        )
        with pytest.raises(RuntimeError):
            await executor.execute(
                RequestContext(str(uuid4()), "app"),
                InferenceRequest("m", (Message("user", "secret"),)),
                policy,
                "approved",
                Provider(),
            )
        with sqlite3.connect(path) as connection:
            events = connection.execute(
                "SELECT event FROM audit_events ORDER BY id"
            ).fetchall()
        assert events == [("outbound_attempt",), ("outbound_failure",)]

    asyncio.run(run())
