"""Transactional, idempotent execution accounting shared by domain extensions."""
from __future__ import annotations

import math
import time
from .store import StateConflict, dumps
from ..security import canonical_digest

DIMENSIONS = frozenset({"backend_calls", "model_calls", "tool_calls", "tokens", "seconds", "cost"})


class LedgerLimitExceeded(RuntimeError):
    pass


def _amounts(value, *, limits=False):
    if not isinstance(value, dict) or set(value) - DIMENSIONS:
        raise ValueError("unsupported budget dimensions")
    for amount in value.values():
        if limits and amount is None:
            continue
        if type(amount) not in (int, float) or not math.isfinite(amount) or amount < 0:
            raise ValueError("budget amounts must be nonnegative and finite")
    return dict(value)


class BudgetLedger:
    def __init__(self, store):
        self.store = store

    def open(self, account, *, limits=None, parent=None, db=None):
        limits = _amounts(limits or {}, limits=True)
        if db is None:
            with self.store.transaction() as db:
                return self.open(account, limits=limits, parent=parent, db=db)
        if not isinstance(account, str) or not account or account == parent:
            raise ValueError("invalid budget account")
        existing = self.store.get("budget_account", account, db)
        if existing:
            if existing["limits"] != limits or existing["parent"] != parent:
                raise StateConflict("budget account configuration changed")
            return existing
        if parent and self.store.get("budget_account", parent, db) is None:
            raise KeyError(parent)
        return self.store.put("budget_account", dict(id=account, agent=account, parent=parent,
                              limits=limits, used={}, reserved={}, unknown={}), db)

    def _chain(self, account, db):
        chain, seen = [], set()
        while account:
            if account in seen or len(seen) >= 64:
                raise StateConflict("invalid budget ancestry")
            seen.add(account)
            item = self.store.get("budget_account", account, db)
            if item is None:
                raise KeyError(account)
            chain.append(item)
            account = item["parent"]
        return chain

    @staticmethod
    def _key(account, key):
        if not isinstance(key, str) or not 1 <= len(key) <= 256:
            raise ValueError("invalid budget idempotency key")
        return canonical_digest({"account": account, "key": key})

    def reserve(self, account, key, amounts, *, db=None):
        amounts = _amounts(amounts)
        if db is None:
            with self.store.transaction() as db:
                return self.reserve(account, key, amounts, db=db)
        identity = self._key(account, key)
        previous = self.store.get("budget_reservation", identity, db)
        if previous:
            if previous["amounts"] != amounts:
                raise StateConflict("budget idempotency key reused with different amounts")
            return previous
        chain = self._chain(account, db)
        for item in chain:
            for dimension, limit in item["limits"].items():
                if limit is not None and (item["unknown"].get(dimension, 0) or
                        item["used"].get(dimension, 0) + item["reserved"].get(dimension, 0)
                        + amounts.get(dimension, 0) > limit):
                    raise LedgerLimitExceeded("budget exhausted or unsettled: " + dimension)
        for item in chain:
            for dimension, amount in amounts.items():
                item["reserved"][dimension] = item["reserved"].get(dimension, 0) + amount
            self.store.put("budget_account", item, db)
        return self.store.put("budget_reservation", dict(id=identity, agent=account,
                              amounts=amounts, status="reserved"), db)

    def settle(self, account, key, actual, *, unknown=(), db=None):
        actual = _amounts(actual)
        unknown = sorted(set(unknown))
        if set(unknown) - DIMENSIONS or set(unknown) & set(actual):
            raise ValueError("invalid unknown budget dimensions")
        if db is None:
            with self.store.transaction() as db:
                return self.settle(account, key, actual, unknown=unknown, db=db)
        record = self.store.get("budget_reservation", self._key(account, key), db)
        if record is None:
            raise KeyError(key)
        if record["status"] != "reserved":
            if record["actual"] != actual or record["unknown"] != unknown:
                raise StateConflict("budget settlement already committed")
            return record
        for item in self._chain(account, db):
            for dimension, amount in record["amounts"].items():
                item["reserved"][dimension] -= amount
            for dimension, amount in actual.items():
                item["used"][dimension] = item["used"].get(dimension, 0) + amount
            for dimension in unknown:
                item["unknown"][dimension] = item["unknown"].get(dimension, 0) + 1
            # Actual costs are evidence, even if the provider exceeded a reservation.
            item["overdrawn"] = any(limit is not None and item["used"].get(d, 0) > limit
                                    for d, limit in item["limits"].items())
            self.store.put("budget_account", item, db)
        record.update(status="unknown" if unknown else "settled", actual=actual, unknown=unknown)
        return self.store.put("budget_reservation", record, db)

    def reconcile(self, account, key, actual):
        actual = _amounts(actual)
        with self.store.transaction() as db:
            record = self.store.get("budget_reservation", self._key(account, key), db)
            if not record or record["status"] != "unknown":
                raise StateConflict("reservation is not awaiting usage reconciliation")
            if set(actual) != set(record["unknown"]):
                raise ValueError("reconciliation must resolve exactly the unknown dimensions")
            for item in self._chain(account, db):
                for dimension, amount in actual.items():
                    item["unknown"][dimension] -= 1
                    item["used"][dimension] = item["used"].get(dimension, 0) + amount
                item["overdrawn"] = any(limit is not None and item["used"].get(d, 0) > limit
                                        for d, limit in item["limits"].items())
                self.store.put("budget_account", item, db)
            record["actual"].update(actual)
            record.update(status="settled", unknown=[])
            return self.store.put("budget_reservation", record, db)

    def snapshot(self, account):
        value = self.store.get("budget_account", account)
        if value is None:
            raise KeyError(account)
        return value

    async def execute_backend(self, account, key, backend, request):
        """Domain adapters use the same reservation/settlement path as plain tasks."""
        with self.store.transaction() as db:
            record = self.reserve(account, key, {"backend_calls": 1, "seconds": request.timeout}, db=db)
            if record['status'] != 'reserved' or record.get('dispatched'):
                raise StateConflict('backend operation was already dispatched; reconcile or create a new attempt')
            record['dispatched'] = True
            self.store.put('budget_reservation', record, db)
        started, result = time.monotonic(), None
        try:
            result = await backend.execute(request)
            return result
        finally:
            usage = {"backend_calls": 1, "seconds": max(0, time.monotonic() - started)}
            reported = getattr(result, "usage", None) or {}
            if isinstance(reported, dict):
                for source, dimension in (("total_tokens", "tokens"), ("model_calls", "model_calls"),
                                          ("tool_calls", "tool_calls"), ("cost", "cost")):
                    value = reported.get(source)
                    if type(value) in (int, float) and math.isfinite(value) and value >= 0:
                        usage[dimension] = value
            self.settle(account, key, usage, unknown={"tokens", "model_calls", "tool_calls", "cost"} - usage.keys())


# ---------------------------------------------------------------------------
# Minimal side-effect reservation ledger (H3 phase 3)
#
# BudgetLedger above accounts for budget dimensions on accounts.  The minimal
# ledger below tracks one side-effect operation per H2 idempotency key:
#
#   (none) --reserve--> reserved --settle--> settled
#                            |--release--> released --reserve--> reserved
#                            |--freeze--> frozen (unknown; not released)
#   frozen --reconcile(settled|released)--> settled | released
#
# Records are stored in the existing ControlStore ``records`` table under
# LEDGER_RECORD_KIND, so no schema migration is required.  Transitions run in
# ControlStore write transactions (BEGIN IMMEDIATE), which makes concurrent
# reserves and duplicate settle/release/freeze callbacks deterministic.
# ---------------------------------------------------------------------------

LEDGER_RECORD_KIND = "side_effect_ledger"
DEFAULT_LEDGER_SCOPE = "tool"

LEDGER_RESERVED = "reserved"
LEDGER_SETTLED = "settled"
LEDGER_RELEASED = "released"
LEDGER_FROZEN = "frozen"
LEDGER_STATUSES = frozenset({
    LEDGER_RESERVED,
    LEDGER_SETTLED,
    LEDGER_RELEASED,
    LEDGER_FROZEN,
})

_MAX_LEDGER_REASON = 4096


def _ledger_reason(reason):
    if reason is None:
        return ""
    if not isinstance(reason, str):
        raise TypeError("ledger reason must be a string or None")
    if len(reason) > _MAX_LEDGER_REASON:
        return reason[:_MAX_LEDGER_REASON] + " [truncated]"
    return reason


class MinimalLedger:
    """Minimal reserve/settle/release/freeze ledger keyed by idempotency key.

    State machine:
    - ``reserve(key)`` creates a ``reserved`` hold. A new attempt is only
      admitted when the key is unknown or was explicitly ``released``.
    - ``settle(key)`` confirms a successful side effect (``reserved`` ->
      ``settled``). Repeated settle callbacks are idempotent no-ops.
    - ``release(key)`` confirms the operation did not execute (``reserved`` ->
      ``released``). A released key may be reserved again.
    - ``freeze(key, reason=...)`` marks an unknown outcome (``reserved`` ->
      ``frozen``). Frozen holds are never released by release/reserve and can
      only be resolved through :meth:`reconcile`.
    - ``reconcile(key, status="settled"|"released")`` resolves a frozen key
      after an unknown outcome was adjudicated (H2 status values ``completed``
      and ``failed`` are accepted as aliases).

    The ledger only stores state; it does not modify ``BudgetLedger`` accounts.
    """

    record_kind = LEDGER_RECORD_KIND

    def __init__(self, store, *, scope: str = DEFAULT_LEDGER_SCOPE):
        if not isinstance(scope, str) or not scope or len(scope.encode("utf-8")) > 256:
            raise ValueError("scope must be a non-empty string of at most 256 bytes")
        self.store = store
        self.scope = scope

    def _identity(self, key: str) -> str:
        if not isinstance(key, str) or not key:
            raise ValueError("ledger key must be a non-empty string")
        return canonical_digest({"agent": self.scope, "key": key})

    def _load(self, identity: str, key: str, db):
        record = self.store.get(self.record_kind, identity, db)
        if record is not None and record.get("key") != key:
            raise StateConflict("ledger key identity conflict")
        if record is not None and record.get("status") not in LEDGER_STATUSES:
            raise StateConflict("unsupported ledger record state")
        return record

    def get(self, key: str):
        """Return the ledger record for *key* or ``None`` if it does not exist."""
        identity = self._identity(key)
        record = self.store.get(self.record_kind, identity)
        if record is not None and record.get("key") != key:
            raise StateConflict("ledger key identity conflict")
        if record is not None and record.get("status") not in LEDGER_STATUSES:
            raise StateConflict("unsupported ledger record state")
        return record

    def reserve(self, key: str) -> dict:
        ident = self._identity(key)
        with self.store.transaction() as db:
            record = self._load(ident, key, db)
            now = time.time()
            if record is None:
                return self.store.put(self.record_kind, {
                    "id": ident,
                    "agent": self.scope,
                    "key": key,
                    "status": LEDGER_RESERVED,
                    "created_at": now,
                    "updated_at": now,
                    "reserved_at": now,
                    "reserve_count": 1,
                }, db)
            status = record["status"]
            if status == LEDGER_RELEASED:
                record["status"] = LEDGER_RESERVED
                record["updated_at"] = now
                record["reserved_at"] = now
                record["reserve_count"] = int(record.get("reserve_count", 1)) + 1
                for field in ("reason", "frozen_at", "reconciled_at",
                              "released_at", "settled_at", "reconcile_reason"):
                    record.pop(field, None)
                return self.store.put(self.record_kind, record, db)
            if status == LEDGER_RESERVED:
                raise StateConflict("ledger key is already reserved")
            if status == LEDGER_FROZEN:
                raise StateConflict("ledger key is frozen awaiting reconciliation")
            raise StateConflict("ledger key is already " + status)

    def settle(self, key: str) -> dict:
        ident = self._identity(key)
        with self.store.transaction() as db:
            record = self._load(ident, key, db)
            if record is None:
                raise KeyError(key)
            status = record["status"]
            if status == LEDGER_SETTLED:
                # Duplicate success callback: never settle twice.
                return record
            if status == LEDGER_FROZEN:
                raise StateConflict("ledger key is frozen; reconcile it before settling")
            if status != LEDGER_RESERVED:
                raise StateConflict("only a reserved ledger key can be settled")
            now = time.time()
            record["status"] = LEDGER_SETTLED
            record["settled_at"] = now
            record["updated_at"] = now
            return self.store.put(self.record_kind, record, db)

    def release(self, key: str) -> dict:
        ident = self._identity(key)
        with self.store.transaction() as db:
            record = self._load(ident, key, db)
            if record is None:
                raise KeyError(key)
            status = record["status"]
            if status == LEDGER_RELEASED:
                # Duplicate release callback is an idempotent no-op.
                return record
            if status == LEDGER_FROZEN:
                raise StateConflict(
                    "ledger key is frozen; reconcile it before releasing"
                )
            if status != LEDGER_RESERVED:
                raise StateConflict("only a reserved ledger key can be released")
            now = time.time()
            record["status"] = LEDGER_RELEASED
            record["released_at"] = now
            record["updated_at"] = now
            return self.store.put(self.record_kind, record, db)

    def freeze(self, key: str, *, reason: str | None = None) -> dict:
        reason_text = _ledger_reason(reason)
        ident = self._identity(key)
        with self.store.transaction() as db:
            record = self._load(ident, key, db)
            if record is None:
                raise KeyError(key)
            status = record["status"]
            if status == LEDGER_FROZEN:
                if reason_text and record.get("reason") != reason_text:
                    record["reason"] = reason_text
                    record["updated_at"] = time.time()
                    return self.store.put(self.record_kind, record, db)
                return record
            if status != LEDGER_RESERVED:
                raise StateConflict(
                    "only a reserved ledger key can be frozen"
                )
            now = time.time()
            record["status"] = LEDGER_FROZEN
            record["reason"] = reason_text
            record["frozen_at"] = now
            record["updated_at"] = now
            return self.store.put(self.record_kind, record, db)

    def reconcile(self, key: str, status: str | None = None, *,
                  outcome: str | None = None,
                  reason: str | None = None) -> dict:
        if status is not None and outcome is not None and status != outcome:
            raise ValueError("specify only one of status/outcome")
        requested = status if status is not None else outcome
        if not isinstance(requested, str) or not requested.strip():
            raise ValueError("reconcile requires status 'settled' or 'released'")
        normalized = requested.strip().lower()
        if normalized in ("settled", "completed"):
            target = LEDGER_SETTLED
        elif normalized in ("released", "failed"):
            target = LEDGER_RELEASED
        else:
            raise ValueError(
                "reconcile status must be 'settled' (completed) or 'released' (failed)"
            )
        reason_text = _ledger_reason(reason)
        ident = self._identity(key)
        with self.store.transaction() as db:
            record = self._load(ident, key, db)
            if record is None:
                raise KeyError(key)
            current = record["status"]
            if current == LEDGER_FROZEN:
                now = time.time()
                record["status"] = target
                record["reconciled_at"] = now
                record["updated_at"] = now
                if target == LEDGER_SETTLED:
                    record["settled_at"] = now
                else:
                    record["released_at"] = now
                if reason_text:
                    record["reconcile_reason"] = reason_text
                return self.store.put(self.record_kind, record, db)
            if current == target:
                # Duplicate reconciliation verdict is idempotent.
                return record
            if current == LEDGER_RESERVED:
                raise StateConflict(
                    "ledger key is not frozen; freeze it before reconciliation"
                )
            raise StateConflict("ledger key is already " + current)
