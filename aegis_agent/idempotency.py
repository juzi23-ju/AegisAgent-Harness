#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""H2 idempotency primitives for the tool dispatcher.

This module contains the pluggable idempotency store interface, an in-memory
implementation, and canonical parameter hashing used to build idempotency keys.

The durable ``persistent.ControlStore`` implementation lives in
``aegis_agent.persistent.idempotency``; the dispatcher only depends on the
:class:`IdempotencyStore` interface, so callers may supply either the in-memory
store or the durable store.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import time
from abc import ABC, abstractmethod
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional


IDEMPOTENCY_KEY_VERSION = "v1"

# Defaults for bounded terminal retention in InMemoryIdempotencyStore.
DEFAULT_MAX_TERMINAL_ENTRIES = 10_000
DEFAULT_TERMINAL_TTL_SECONDS = 3600.0

# Sentinel used when the caller does not provide a session id. Callers that
# invoke dispatch() without session_id all share this single default scope;
# callers that need isolation between sessions must pass a distinct session_id.
DEFAULT_SESSION_ID = "__aegis_agent_default_session__"


class IdempotencyKeyError(ValueError):
    """Raised when tool parameters cannot be canonicalized for an idempotency key."""


class IdempotencyUnknownError(RuntimeError):
    """Raised when a keyed execution ended with an unknown outcome.

    This happens when an execution times out, crashes, or is interrupted after
    it may already have produced side effects. The key is never re-executed
    automatically: callers receive this error until a host or program
    reconciles the key to ``completed`` or ``failed``.
    """

    def __init__(self, key: str, reason: str = "") -> None:
        self.key = key
        self.reason = reason
        message = (
            "Idempotency outcome is unknown and requires reconciliation "
            f"(key={key!r})"
        )
        if reason:
            message += f": {reason}"
        super().__init__(message)


def canonicalize_params(value: Any, _active: Optional[set] = None) -> Any:
    """Return a type-tagged, deterministic representation of *value*.

    Rules:
    - dict: keys sorted; non-string keys are rejected.
    - list: order preserved.
    - types are distinguished (bool != int, int != str, float != int, etc.).
    - unsupported types / cyclic structures raise :class:`IdempotencyKeyError`.

    This never falls back to ``str()`` so distinct values cannot silently collide.
    """
    if _active is None:
        _active = set()
    if value is None:
        return ["none"]
    if isinstance(value, bool):
        return ["bool", value]
    if isinstance(value, int):
        return ["int", str(value)]
    if isinstance(value, float):
        # float.hex() is deterministic and distinguishes -0.0, inf, nan, etc.
        return ["float", value.hex()]
    if isinstance(value, str):
        return ["str", value]
    if isinstance(value, (list, dict)):
        marker = id(value)
        if marker in _active:
            raise IdempotencyKeyError("Cyclic parameter structure is not serializable.")
        _active.add(marker)
        try:
            if isinstance(value, list):
                return ["list", [canonicalize_params(item, _active) for item in value]]
            if not all(isinstance(k, str) for k in value.keys()):
                raise IdempotencyKeyError("Parameter object keys must be strings.")
            encoded = [
                [key, canonicalize_params(value[key], _active)]
                for key in sorted(value.keys())
            ]
            return ["dict", encoded]
        finally:
            _active.discard(marker)
    raise IdempotencyKeyError(
        f"Unsupported parameter type `{type(value).__name__}` for idempotency key."
    )


def canonical_params_json(params: Any) -> str:
    """Serialize *params* to the canonical JSON string used for hashing."""
    canonical = canonicalize_params(params)
    return json.dumps(canonical, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def hash_canonical_params(canonical_params: Any) -> str:
    """Return the SHA-256 hash of an already canonicalized parameter value."""
    serialized = json.dumps(
        canonical_params, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def hash_tool_params(params: Any) -> str:
    """Return the SHA-256 hash of the canonicalized tool parameters."""
    return hash_canonical_params(canonicalize_params(params))


def build_idempotency_key(
    *,
    version: str,
    session_id: str,
    tool_name: str,
    params: Any,
    explicit_key: Optional[str] = None,
) -> str:
    """Build the idempotency key: version + scope + operation + key material.

    Without *explicit_key* the key material is the SHA-256 hash of the
    canonicalized parameters. When *explicit_key* is supplied (for example by
    ``submit_job``), it is embedded verbatim as the key material while *params*
    are still canonicalized so stores can reject same-key/different-params
    reuse. Callers that need the canonical parameter fingerprint can call
    :func:`hash_tool_params` with the same parameters.

    Raises:
        IdempotencyKeyError: if *params* cannot be canonicalized or
            *explicit_key* is invalid.
    """
    if not isinstance(version, str) or not version:
        raise IdempotencyKeyError("Idempotency key version must be a non-empty string.")
    if not isinstance(session_id, str):
        raise IdempotencyKeyError("Session id must be a string.")
    if not isinstance(tool_name, str):
        raise IdempotencyKeyError("Tool name must be a string.")
    params_hash = hash_tool_params(params)
    if explicit_key is not None:
        if not isinstance(explicit_key, str) or not 1 <= len(explicit_key) <= 256:
            raise IdempotencyKeyError(
                "Explicit idempotency key must be a non-empty string of at most 256 characters."
            )
        material = "explicit:" + explicit_key
    else:
        material = params_hash
    # JSON-encode the tuple so separators inside session/tool names cannot collide.
    return json.dumps(
        [version, session_id, tool_name, material],
        ensure_ascii=False,
        separators=(",", ":"),
    )


@dataclass(frozen=True)
class IdempotencyOutcome:
    """Result of reserving/looking up an idempotency key.

    ``owner`` is True for the single caller that must execute the tool and then
    call :meth:`IdempotencyStore.complete`, :meth:`IdempotencyStore.fail`, or
    :meth:`IdempotencyStore.mark_unknown`. Non-owner callers receive the
    terminal ``result`` or ``error`` of the owner. When ``unknown`` is True the
    execution outcome cannot be determined and ``error`` is an
    :class:`IdempotencyUnknownError`; callers must not re-execute the operation
    until the key is reconciled.
    """

    owner: bool
    result: Any = None
    error: Optional[BaseException] = None
    unknown: bool = False


class IdempotencyStore(ABC):
    """Pluggable store interface for dispatcher idempotency.

    Semantics:
    - ``get_or_reserve(key)`` atomically either reserves the key for this caller
      (returning ``owner=True``) or waits until the reserved execution reaches a
      terminal state and returns the cached result/error (``owner=False``).
    - ``complete(key, result)`` stores the terminal successful result.
    - ``fail(key, error)`` stores the terminal error; it is returned to later
      callers and is never retried automatically.
    - ``mark_unknown(key, reason=None)`` records that the outcome cannot be
      determined (timeout, crash, or lost worker). Later callers receive
      ``owner=False, unknown=True`` and the operation is not re-executed.
    - ``reconcile(key, status=..., result=..., error=...)`` resolves an
      ``unknown`` key to ``completed`` (with a result) or ``failed`` (with an
      error). This is the manual/programmatic reconciliation entry point.
    - ``release(key)`` discards a pending reservation (for example when the
      owner was cancelled before reaching a terminal state) so waiters/new
      callers may execute. Terminal and unknown keys are never released.
    """

    @abstractmethod
    async def get_or_reserve(self, key: str) -> IdempotencyOutcome:
        raise NotImplementedError

    @abstractmethod
    async def complete(self, key: str, result: Any) -> None:
        raise NotImplementedError

    @abstractmethod
    async def fail(self, key: str, error: BaseException) -> None:
        raise NotImplementedError

    @abstractmethod
    async def release(self, key: str) -> None:
        raise NotImplementedError

    @abstractmethod
    async def mark_unknown(self, key: str, reason: Optional[str] = None) -> None:
        raise NotImplementedError

    @abstractmethod
    async def reconcile(
        self,
        key: str,
        *,
        status: str,
        result: Any = None,
        error: Optional[BaseException] = None,
    ) -> None:
        raise NotImplementedError

    async def reconcile_completed(self, key: str, result: Any) -> None:
        """Convenience wrapper for ``reconcile(..., status="completed")``."""
        await self.reconcile(key, status="completed", result=result)

    async def reconcile_failed(self, key: str, error: BaseException) -> None:
        """Convenience wrapper for ``reconcile(..., status="failed")``."""
        await self.reconcile(key, status="failed", error=error)


class _InMemoryEntry:
    __slots__ = (
        "event",
        "status",
        "result",
        "error",
        "reason",
        "released",
        "terminal_at",
    )

    def __init__(self) -> None:
        self.event = asyncio.Event()
        self.status = "pending"
        self.result: Any = None
        self.error: Optional[BaseException] = None
        self.reason = ""
        self.released = False
        self.terminal_at: Optional[float] = None


_TERMINAL_STATUSES = ("completed", "failed")


class InMemoryIdempotencyStore(IdempotencyStore):
    """In-memory idempotency store backed by a dict plus an asyncio lock.

    Terminal (``completed``/``failed``) entries are retained only within a
    bounded retention window:

    - ``max_terminal_entries`` caps the number of terminal entries kept; when
      exceeded, the least-recently-used terminal entry is evicted.
    - ``terminal_ttl_seconds`` expires a terminal entry once that many seconds
      have elapsed since it became terminal. Expiry is evaluated lazily on
      access/insert using ``clock`` (default :func:`time.monotonic`).

    Pending and ``unknown`` entries are never evicted or expired. Once a
    terminal entry is evicted or expires, its key is treated as absent: a later
    call for the same key reserves and executes the operation again. Dedup is
    therefore guaranteed only while the terminal entry stays inside this
    retention window; eviction at the window boundary is the documented limit
    of replay protection.
    """

    def __init__(
        self,
        *,
        max_terminal_entries: int = DEFAULT_MAX_TERMINAL_ENTRIES,
        terminal_ttl_seconds: float = DEFAULT_TERMINAL_TTL_SECONDS,
        clock: Optional[Callable[[], float]] = None,
    ) -> None:
        if (
            isinstance(max_terminal_entries, bool)
            or not isinstance(max_terminal_entries, int)
            or max_terminal_entries < 1
        ):
            raise ValueError("max_terminal_entries must be a positive integer")
        if (
            isinstance(terminal_ttl_seconds, bool)
            or not isinstance(terminal_ttl_seconds, (int, float))
            or not math.isfinite(terminal_ttl_seconds)
            or terminal_ttl_seconds <= 0
        ):
            raise ValueError("terminal_ttl_seconds must be a positive finite number")
        if clock is None:
            clock = time.monotonic
        elif not callable(clock):
            raise TypeError("clock must be callable or None")
        self._max_terminal_entries = max_terminal_entries
        self._terminal_ttl_seconds = float(terminal_ttl_seconds)
        self._clock = clock
        self._entries: Dict[str, _InMemoryEntry] = {}
        # LRU order over terminal entries only (least recently used first).
        self._terminals: OrderedDict[str, _InMemoryEntry] = OrderedDict()
        # Terminal transition order for lazy TTL expiry (oldest first).
        self._terminal_expiry: OrderedDict[str, float] = OrderedDict()
        self._lock = asyncio.Lock()

    def _now(self) -> float:
        return float(self._clock())

    def _is_expired(self, entry: _InMemoryEntry, now: float) -> bool:
        if entry.terminal_at is None:
            return False
        return now - entry.terminal_at >= self._terminal_ttl_seconds

    def _drop_terminal(self, key: str, entry: _InMemoryEntry) -> None:
        if self._entries.get(key) is entry:
            del self._entries[key]
        if self._terminals.get(key) is entry:
            del self._terminals[key]
        self._terminal_expiry.pop(key, None)

    def _prune_expired_terminals(self, now: float) -> None:
        while self._terminal_expiry:
            key, terminal_at = next(iter(self._terminal_expiry.items()))
            if now - terminal_at < self._terminal_ttl_seconds:
                break
            del self._terminal_expiry[key]
            entry = self._terminals.get(key)
            if entry is not None and entry.terminal_at == terminal_at:
                if self._entries.get(key) is entry:
                    del self._entries[key]
                del self._terminals[key]

    def _record_terminal(self, key: str, entry: _InMemoryEntry) -> None:
        now = self._now()
        entry.terminal_at = now
        self._terminals.pop(key, None)
        self._terminals[key] = entry
        self._terminals.move_to_end(key)
        self._terminal_expiry.pop(key, None)
        self._terminal_expiry[key] = now
        self._prune_expired_terminals(now)
        while len(self._terminals) > self._max_terminal_entries:
            evicted_key, evicted_entry = self._terminals.popitem(last=False)
            self._terminal_expiry.pop(evicted_key, None)
            if self._entries.get(evicted_key) is evicted_entry:
                del self._entries[evicted_key]

    @staticmethod
    def _outcome_for(key: str, entry: _InMemoryEntry) -> Optional[IdempotencyOutcome]:
        if entry.status == "completed":
            return IdempotencyOutcome(owner=False, result=entry.result)
        if entry.status == "failed":
            return IdempotencyOutcome(owner=False, error=entry.error)
        if entry.status == "unknown":
            return IdempotencyOutcome(
                owner=False,
                error=IdempotencyUnknownError(key, entry.reason),
                unknown=True,
            )
        if entry.status != "pending":
            raise RuntimeError(f"Unsupported idempotency entry state `{entry.status}`.")
        return None

    async def get_or_reserve(self, key: str) -> IdempotencyOutcome:
        while True:
            async with self._lock:
                now = self._now()
                self._prune_expired_terminals(now)
                entry = self._entries.get(key)
                if entry is not None and entry.status in _TERMINAL_STATUSES:
                    if self._is_expired(entry, now):
                        self._drop_terminal(key, entry)
                        entry = None
                    elif key in self._terminals:
                        self._terminals.move_to_end(key)
                if entry is None:
                    self._entries[key] = _InMemoryEntry()
                    return IdempotencyOutcome(owner=True)
                outcome = self._outcome_for(key, entry)
                if outcome is not None:
                    return outcome
                waiting_on = entry

            await waiting_on.event.wait()
            if waiting_on.released:
                # The owner was cancelled without a terminal result; re-contend.
                continue
            # Re-check the entry state under the lock after waking up.

    async def complete(self, key: str, result: Any) -> None:
        async with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                raise KeyError(f"No reserved idempotency key `{key}`.")
            if entry.status in _TERMINAL_STATUSES:
                return
            if entry.status == "unknown":
                raise RuntimeError(
                    "Idempotency outcome is unknown; reconcile it before completing."
                )
            if entry.status != "pending":
                raise RuntimeError(f"Unsupported idempotency entry state `{entry.status}`.")
            entry.result = result
            entry.error = None
            entry.status = "completed"
            entry.event.set()
            self._record_terminal(key, entry)

    async def fail(self, key: str, error: BaseException) -> None:
        if not isinstance(error, BaseException):
            raise TypeError("error must be an exception instance")
        async with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                raise KeyError(f"No reserved idempotency key `{key}`.")
            if entry.status in ("completed", "failed"):
                return
            if entry.status == "unknown":
                raise RuntimeError(
                    "Idempotency outcome is unknown; reconcile it before failing."
                )
            if entry.status != "pending":
                raise RuntimeError(f"Unsupported idempotency entry state `{entry.status}`.")
            entry.error = error
            entry.result = None
            entry.status = "failed"
            entry.event.set()
            self._record_terminal(key, entry)

    async def release(self, key: str) -> None:
        async with self._lock:
            entry = self._entries.get(key)
            if entry is None or entry.status != "pending":
                return
            entry.released = True
            del self._entries[key]
            entry.event.set()

    async def mark_unknown(self, key: str, reason: Optional[str] = None) -> None:
        if reason is not None and not isinstance(reason, str):
            raise TypeError("reason must be a string or None")
        async with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                raise KeyError(f"No idempotency key `{key}` to mark unknown.")
            if entry.status in ("completed", "failed"):
                raise RuntimeError(
                    "Completed or failed idempotency outcomes cannot be marked unknown."
                )
            if entry.status == "unknown":
                if reason is not None:
                    entry.reason = reason
                return
            if entry.status != "pending":
                raise RuntimeError(f"Unsupported idempotency entry state `{entry.status}`.")
            entry.status = "unknown"
            entry.reason = reason or ""
            entry.result = None
            entry.error = None
            entry.event.set()

    async def reconcile(
        self,
        key: str,
        *,
        status: str,
        result: Any = None,
        error: Optional[BaseException] = None,
    ) -> None:
        if status not in ("completed", "failed"):
            raise ValueError("reconcile status must be `completed` or `failed`")
        if status == "completed":
            if error is not None:
                raise ValueError("completed reconciliation must not include an error")
        elif not isinstance(error, BaseException):
            raise TypeError("failed reconciliation requires an exception instance as error")
        async with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                raise KeyError(f"No idempotency key `{key}` to reconcile.")
            if entry.status != "unknown":
                raise RuntimeError("only unknown idempotency outcomes can be reconciled")
            if status == "completed":
                entry.status = "completed"
                entry.result = result
                entry.error = None
            else:
                entry.status = "failed"
                entry.error = error
                entry.result = None
            entry.reason = ""
            entry.event.set()
            self._record_terminal(key, entry)

    def unknown_keys(self) -> list[str]:
        """Return keys currently awaiting reconciliation (in-memory snapshot)."""
        return [key for key, entry in self._entries.items() if entry.status == "unknown"]