"""R8 regression test: SSE polling must not block the asyncio event loop.

The fake execution service performs blocking ``time.sleep`` calls inside
``get``/``list_events`` (like synchronous sqlite + lock reads). A concurrent
asyncio ticker must keep advancing while those calls are in flight.
"""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

import httpx  # noqa: E402

from aegis_agent.service import create_app  # noqa: E402


_NON_TERMINAL_STATUS = object()


class _FakeEvent:
    def __init__(self, seq: int, *, terminal: bool) -> None:
        self.seq = seq
        self.type = "run.succeeded" if terminal else "run.running"
        self.is_terminal = terminal

    def to_sse_data(self) -> dict[str, object]:
        return {
            "seq": self.seq,
            "type": self.type,
            "status": "succeeded" if self.is_terminal else "running",
        }


class _SlowFakeService:
    """Synchronous store double that blocks for 0.3s on each read."""

    def __init__(self, sleep_seconds: float = 0.3) -> None:
        self.sleep_seconds = sleep_seconds
        self.block_windows: list[tuple[float, float]] = []
        self.list_calls = 0
        self.get_calls = 0
        self.validate_calls = 0

    def _block(self) -> None:
        started = time.monotonic()
        time.sleep(self.sleep_seconds)
        self.block_windows.append((started, time.monotonic()))

    def get(self, run_id: str):
        self.get_calls += 1
        self._block()
        return SimpleNamespace(id=run_id, owner="local-dev", status=_NON_TERMINAL_STATUS)

    def validate_event_cursor(self, run_id: str, cursor: int) -> None:
        self.validate_calls += 1

    def list_events(self, run_id: str, after: int = 0, limit: int = 100):
        self.list_calls += 1
        self._block()
        if self.list_calls == 1:
            return []
        return [_FakeEvent(seq=1, terminal=True)]

    def close(self) -> None:
        pass


def test_sse_poll_waits_off_the_event_loop(monkeypatch):
    for name in (
        "AEGIS_SERVICE_TOKEN",
        "AEGIS_SERVICE_TOKENS",
        "AEGIS_REQUIRE_AUTH",
    ):
        monkeypatch.delenv(name, raising=False)

    fake = _SlowFakeService(sleep_seconds=0.3)
    app = create_app(
        service=fake,
        poll_interval=0.01,
        heartbeat_interval=60.0,
        sse_batch_size=10,
    )

    async def scenario() -> tuple[int, str, list[float]]:
        ticks: list[float] = []
        stop = asyncio.Event()

        async def ticker() -> None:
            while not stop.is_set():
                ticks.append(time.monotonic())
                await asyncio.sleep(0.01)

        ticker_task = asyncio.create_task(ticker())
        try:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://testserver"
            ) as client:
                response = await client.get("/runs/run-1/events")
        finally:
            stop.set()
            await ticker_task
        return response.status_code, response.text, ticks

    status_code, body, ticks = asyncio.run(scenario())

    assert status_code == 200
    assert "event: run.succeeded" in body
    assert fake.validate_calls == 1
    # Preflight visibility get, empty list_events, poll get, terminal list_events.
    assert fake.get_calls == 2
    assert fake.list_calls == 2
    assert len(fake.block_windows) == 4

    for started, ended in fake.block_windows:
        during = [t for t in ticks if started + 0.05 < t < ended - 0.05]
        assert during, (
            "asyncio ticker did not run during blocking store call window "
            f"({ended - started:.3f}s); SSE polling is blocking the event loop"
        )
