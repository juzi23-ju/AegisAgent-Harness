"""R8 regression tests: bounded terminal retention in InMemoryIdempotencyStore."""

from __future__ import annotations

import asyncio

import pytest

from aegis_agent.idempotency import IdempotencyUnknownError, InMemoryIdempotencyStore


class _FakeClock:
    def __init__(self, now: float = 0.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_capacity_evicts_oldest_terminal_entry():
    async def scenario() -> None:
        store = InMemoryIdempotencyStore(
            max_terminal_entries=2,
            terminal_ttl_seconds=3600.0,
        )
        assert (await store.get_or_reserve("k1")).owner is True
        await store.complete("k1", "r1")
        assert (await store.get_or_reserve("k2")).owner is True
        await store.fail("k2", ValueError("boom"))

        # Still within capacity: both completed and failed entries dedup.
        first = await store.get_or_reserve("k1")
        assert first.owner is False and first.result == "r1"
        second = await store.get_or_reserve("k2")
        assert second.owner is False and isinstance(second.error, ValueError)

        assert (await store.get_or_reserve("k3")).owner is True
        await store.complete("k3", "r3")

        # k1 was the oldest terminal entry and has been evicted.
        assert (await store.get_or_reserve("k1")).owner is True

        # Recent terminal entries are still retained and deduped.
        still_k2 = await store.get_or_reserve("k2")
        assert still_k2.owner is False and isinstance(still_k2.error, ValueError)
        still_k3 = await store.get_or_reserve("k3")
        assert still_k3.owner is False and still_k3.result == "r3"

        # Re-execution of the evicted key caches a fresh result.
        await store.complete("k1", "r1-new")
        again = await store.get_or_reserve("k1")
        assert again.owner is False and again.result == "r1-new"

    asyncio.run(scenario())


def test_lru_touch_refreshes_terminal_entry():
    async def scenario() -> None:
        store = InMemoryIdempotencyStore(max_terminal_entries=2)
        for key in ("a", "b"):
            assert (await store.get_or_reserve(key)).owner is True
            await store.complete(key, key)

        # Touching "a" makes "b" the least-recently-used terminal entry.
        hit = await store.get_or_reserve("a")
        assert hit.owner is False and hit.result == "a"

        assert (await store.get_or_reserve("c")).owner is True
        await store.complete("c", "c")

        assert (await store.get_or_reserve("a")).result == "a"
        assert (await store.get_or_reserve("c")).result == "c"
        assert (await store.get_or_reserve("b")).owner is True

    asyncio.run(scenario())


def test_pending_and_unknown_are_never_evicted_or_expired():
    async def scenario() -> None:
        clock = _FakeClock()
        store = InMemoryIdempotencyStore(
            max_terminal_entries=1,
            terminal_ttl_seconds=10.0,
            clock=clock,
        )
        assert (await store.get_or_reserve("pending")).owner is True
        assert (await store.get_or_reserve("unknown")).owner is True
        await store.mark_unknown("unknown", "lost worker")

        for key in ("t1", "t2"):
            assert (await store.get_or_reserve(key)).owner is True
            await store.complete(key, key)

        # Far beyond the TTL: t1 was evicted by capacity, t2 expired by TTL.
        clock.advance(1000.0)
        assert (await store.get_or_reserve("t1")).owner is True
        assert (await store.get_or_reserve("t2")).owner is True

        # Unknown entries are never evicted or expired.
        unknown = await store.get_or_reserve("unknown")
        assert unknown.owner is False and unknown.unknown is True
        assert isinstance(unknown.error, IdempotencyUnknownError)

        # The pending reservation still exists, so a second caller waits.
        waiter = asyncio.create_task(store.get_or_reserve("pending"))
        await asyncio.sleep(0.01)
        assert not waiter.done()
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter

    asyncio.run(scenario())


def test_terminal_ttl_expiry_with_fake_clock():
    async def scenario() -> None:
        clock = _FakeClock(100.0)
        store = InMemoryIdempotencyStore(
            terminal_ttl_seconds=10.0,
            clock=clock,
        )
        assert (await store.get_or_reserve("done")).owner is True
        await store.complete("done", "cached")
        assert (await store.get_or_reserve("bad")).owner is True
        await store.fail("bad", ValueError("boom"))

        # Within TTL dedup holds.
        clock.advance(9.9)
        done = await store.get_or_reserve("done")
        assert done.owner is False and done.result == "cached"
        bad = await store.get_or_reserve("bad")
        assert bad.owner is False and isinstance(bad.error, ValueError)

        # At the TTL boundary expired terminals are treated as absent.
        clock.advance(0.1)
        assert (await store.get_or_reserve("done")).owner is True
        assert (await store.get_or_reserve("bad")).owner is True

        # Expired terminal entries are also pruned lazily on insert.
        clock2 = _FakeClock(0.0)
        store2 = InMemoryIdempotencyStore(
            terminal_ttl_seconds=5.0,
            clock=clock2,
        )
        assert (await store2.get_or_reserve("old")).owner is True
        await store2.complete("old", "old-result")
        assert (await store2.get_or_reserve("new")).owner is True
        clock2.advance(6.0)
        await store2.complete("new", "new-result")
        assert "old" not in store2._entries
        assert "new" in store2._entries
        kept = await store2.get_or_reserve("new")
        assert kept.owner is False and kept.result == "new-result"

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_terminal_entries": 0},
        {"max_terminal_entries": -1},
        {"max_terminal_entries": True},
        {"max_terminal_entries": 1.5},
        {"terminal_ttl_seconds": 0},
        {"terminal_ttl_seconds": -1},
        {"terminal_ttl_seconds": float("inf")},
        {"terminal_ttl_seconds": float("nan")},
        {"terminal_ttl_seconds": True},
    ],
)
def test_invalid_retention_options_are_rejected(kwargs):
    with pytest.raises(ValueError):
        InMemoryIdempotencyStore(**kwargs)
