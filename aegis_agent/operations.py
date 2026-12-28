"""Durable DAG/MCP intent. Unknown operations require external reconciliation.

Reserved intent after process loss never grants permission to replay. This
provides at-most-once automatic dispatch, not external exactly-once execution.
"""
from contextlib import contextmanager
from contextvars import ContextVar
import json
import time
from .security import canonical_digest


class OperationUnknown(RuntimeError):
    outcome = 'unknown'


_scope = ContextVar('aegis_operations', default=None)


@contextmanager
def operation_scope(operations, namespace):
    token = _scope.set((operations, namespace) if operations else None)
    try:
        yield
    finally:
        _scope.reset(token)


def current_operation_scope():
    return _scope.get()


class DurableOperations:
    def __init__(self, store, *, ledger=None):
        self.store, self.ledger = store, ledger
        self.transaction = getattr(store, 'transaction', None) or store._transaction
        with self.transaction() as db:
            db.execute('CREATE TABLE IF NOT EXISTS aegis_operations '
                '(key TEXT PRIMARY KEY,intent TEXT NOT NULL,status TEXT NOT NULL,result TEXT,evidence TEXT,updated REAL)')

    async def execute(self, key, intent, invoke):
        if not isinstance(key, str) or not key or len(key) > 512:
            raise ValueError('invalid stable operation key')
        digest = canonical_digest(intent)
        with self.transaction() as db:
            row = db.execute('SELECT intent,status,result FROM aegis_operations WHERE key=?', (key,)).fetchone()
            if row:
                if row[0] != digest:
                    raise ValueError('stable operation key reused with different intent')
                if row[1] == 'settled':
                    return json.loads(row[2])
                raise OperationUnknown('operation reserved/unknown; reconcile external outcome before retry')
            db.execute('INSERT INTO aegis_operations VALUES(?,?,?,?,?,?)',
                       (key, digest, 'reserved', None, None, time.time()))
        try:
            if self.ledger is not None:
                self.ledger.reserve(key)
            result = await invoke()
            encoded = json.dumps(result, allow_nan=False, ensure_ascii=True)
            if self.ledger is not None:
                self.ledger.settle(key)
            with self.transaction() as db:
                db.execute("UPDATE aegis_operations SET status='settled',result=?,updated=? WHERE key=?",
                           (encoded, time.time(), key))
            return result
        except BaseException as error:
            try:
                if self.ledger is not None:
                    self.ledger.freeze(key, reason='durable operation outcome unknown')
            except Exception:
                # Reserved intent is already durable and is sufficient to stop
                # replay even when the secondary ledger cannot be updated.
                pass
            try:
                with self.transaction() as db:
                    db.execute("UPDATE aegis_operations SET status='unknown',updated=? WHERE key=?",
                               (time.time(), key))
            except Exception:
                pass
            if isinstance(error, (KeyboardInterrupt, SystemExit)):
                raise
            raise OperationUnknown('external outcome unknown; reconciliation required') from error

    def reconcile(self, key, *, result=None, evidence, not_executed=False):
        if not isinstance(evidence, str) or not evidence.strip():
            raise ValueError('reconciliation requires external evidence')
        encoded = json.dumps(result, allow_nan=False, ensure_ascii=True)
        verdict = json.dumps({'not_executed': bool(not_executed), 'evidence': evidence}, sort_keys=True)
        with self.transaction() as db:
            row = db.execute('SELECT status,result,evidence FROM aegis_operations WHERE key=?', (key,)).fetchone()
            if row and row[0] == 'reconciling':
                if row[1] != encoded or row[2] != verdict:
                    raise ValueError('conflicting reconciliation verdict')
            elif not row or row[0] not in ('reserved', 'unknown'):
                raise ValueError('operation is not awaiting reconciliation')
            else:
                db.execute("UPDATE aegis_operations SET status='reconciling',result=?,evidence=?,updated=? WHERE key=?",
                           (encoded, verdict, time.time(), key))
        if self.ledger is not None:
            record = self.ledger.get(key)
            if record is None:
                # Intent may have committed immediately before a process died
                # and before the secondary hold was created. Restore that hold
                # for reconciliation only; this never dispatches the operation.
                record = self.ledger.reserve(key)
            if record and record['status'] == 'reserved':
                self.ledger.freeze(key, reason='operator reconciliation')
            self.ledger.reconcile(key, 'released' if not_executed else 'settled', reason=evidence)
        with self.transaction() as db:
            # Confirmed nonexecution still needs a deliberate new key to dispatch.
            db.execute('UPDATE aegis_operations SET status=?,result=?,evidence=?,updated=? WHERE key=?',
                       ('not_executed' if not_executed else 'settled', encoded, verdict, time.time(), key))
