"""Bounded loop-local single-flight reads after SSE authorization/cursor checks.

Cache identity includes notification generation. Short TTL provides a backstop
when a remote hint is lost; the durable SQLite log remains authoritative.
"""
import asyncio
from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass, field
import json
import math
import threading
import time
from weakref import WeakKeyDictionary


@dataclass
class _Entry:
    task: asyncio.Task
    expires: float = float('inf')
    size: int = 0


@dataclass
class _State:
    entries: OrderedDict = field(default_factory=OrderedDict)
    bytes: int = 0
    hits: int = 0
    misses: int = 0
    pending: set = field(default_factory=set)


class SSEReadCoordinator:
    def __init__(self, *, max_age=.025, max_entries=128, max_bytes=2 * 1024 * 1024,
                 clock=time.monotonic):
        if not math.isfinite(max_age) or max_age < 0:
            raise ValueError('max_age must be finite and nonnegative')
        if any(type(value) is not int or value < 1 for value in (max_entries, max_bytes)):
            raise ValueError('shared read bounds must be positive integers')
        self.max_age, self.max_entries, self.max_bytes = max_age, max_entries, max_bytes
        self.clock = clock
        self._states = WeakKeyDictionary()
        self._lock = threading.Lock()
        self._closed = False

    def _state(self):
        loop = asyncio.get_running_loop()
        with self._lock:
            if self._closed:
                raise RuntimeError('SSE read coordinator closed')
            for previous in list(self._states):
                if previous.is_closed():
                    self._states.pop(previous, None)
            state = self._states.get(loop)
            if state is None:
                state = _State()
                self._states[loop] = state
            return state

    @staticmethod
    def _remove(state, key):
        entry = state.entries.pop(key, None)
        if entry is not None:
            state.bytes -= entry.size

    def _prune(self, state):
        now = self.clock()
        for key, entry in list(state.entries.items()):
            if entry.task.done() and now >= entry.expires:
                self._remove(state, key)
        while state.entries and (len(state.entries) > self.max_entries or state.bytes > self.max_bytes):
            self._remove(state, next(iter(state.entries)))

    def _completed(self, state, key, entry):
        state.pending.discard(entry.task)
        # Always retrieve exceptions, including when all waiters disconnected.
        try:
            result = entry.task.result()
        except BaseException:
            if state.entries.get(key) is entry:
                self._remove(state, key)
            return
        if state.entries.get(key) is not entry:
            return
        try:
            encoded = json.dumps(result, ensure_ascii=False,
                default=lambda value: value.to_dict(), allow_nan=False).encode('utf-8')
            size = len(encoded)
        except (TypeError, ValueError, AttributeError):
            size = self.max_bytes + 1
        if size > self.max_bytes:
            self._remove(state, key)
            return
        entry.size = size
        state.bytes += size
        entry.expires = self.clock() + self.max_age
        self._prune(state)

    async def read(self, key, fetch):
        state = self._state()
        while True:
            if self._closed:
                raise RuntimeError('SSE read coordinator closed')
            self._prune(state)
            entry = state.entries.get(key)
            if entry is not None:
                state.hits += 1
                state.entries.move_to_end(key)
                break
            if len(state.pending) >= self.max_entries:
                await asyncio.wait(tuple(state.pending), return_when=asyncio.FIRST_COMPLETED)
                continue
            state.misses += 1
            entry = _Entry(asyncio.create_task(fetch()))
            state.entries[key] = entry
            state.pending.add(entry.task)
            entry.task.add_done_callback(lambda _, item=entry: self._completed(state, key, item))
            self._prune(state)
            break
        # One disconnected subscriber cannot cancel a query shared by others.
        result = await asyncio.shield(entry.task)
        return deepcopy(result)

    def stats(self):
        state = self._state()
        self._prune(state)
        return {'entries': len(state.entries), 'bytes': state.bytes,
                'pending': len(state.pending), 'hits': state.hits, 'misses': state.misses}

    async def close(self):
        current = asyncio.get_running_loop()
        with self._lock:
            self._closed = True
            states = list(self._states.items())
            self._states.clear()
        pending = []
        for loop, state in states:
            for task in list(state.pending):
                if not task.done():
                    if loop is current:
                        task.cancel()
                        pending.append(task)
                    elif not loop.is_closed():
                        loop.call_soon_threadsafe(task.cancel)
            state.entries.clear()
            state.pending.clear()
            state.bytes = 0
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
