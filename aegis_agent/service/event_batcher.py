"""Coalesce only designated disposable progress events before sequence allocation."""
from copy import deepcopy
from collections import OrderedDict
import threading

LOW_PRIORITY = frozenset({'token.delta', 'run.progress', 'debug.log'})


class EventBatcher:
    def __init__(self, store, *, max_items=32, max_delay=.025, max_bytes=16384, debug_every=10,
                 first_token_immediate=True, max_tracked_runs=4096):
        if max_items < 1 or max_delay <= 0 or max_bytes < 1 or debug_every < 1:
            raise ValueError('invalid event aggregation bounds')
        self.store = store
        self.max_items, self.max_delay = max_items, max_delay
        self.max_bytes, self.debug_every = max_bytes, debug_every
        if type(max_tracked_runs) is not int or max_tracked_runs < 1:
            raise ValueError('max_tracked_runs must be positive')
        self.first_token_immediate = first_token_immediate
        self.max_tracked_runs = max_tracked_runs
        self._token_started = OrderedDict()
        self._pending, self._timers, self._debug = {}, {}, {}
        self._closed = False
        store._event_batcher = self

    def append(self, run_id, event_type, payload=None, *, schema_version=1):
        payload = {} if payload is None else deepcopy(payload)
        with self.store._lock:
            if self._closed:
                raise RuntimeError('event batcher closed')
            if (self.first_token_immediate and event_type == 'token.delta'
                    and isinstance(payload, dict) and isinstance(payload.get('text'), str)
                    and payload['text'] and run_id not in self._token_started):
                self.flush(run_id)
                event = self.store.append_event(run_id, event_type, payload, schema_version=schema_version)
                if event is not None:
                    self._token_started[run_id] = None
                    while len(self._token_started) > self.max_tracked_runs:
                        self._token_started.popitem(last=False)
                return event
            # Nonstandard payloads bypass aggregation without losing fields.
            low = event_type in LOW_PRIORITY and isinstance(payload, dict)
            if event_type == 'debug.log' and low:
                n = self._debug.get(run_id, 0)
                self._debug[run_id] = n + 1
                if n % self.debug_every:
                    return None
                low = False
            if not low:
                self.flush(run_id)
                return self.store.append_event(run_id, event_type, payload, schema_version=schema_version)
            previous = self._pending.get(run_id)
            if previous and (previous[0] != event_type or previous[3] != schema_version):
                self.flush(run_id)
                previous = None
            if previous:
                old_type, old, count, version = previous
                if event_type == 'token.delta' and set(old) == set(payload) == {'text'} and all(
                        isinstance(x.get('text'), str) for x in (old, payload)):
                    payload = {'text': old['text'] + payload['text']}
                elif event_type != 'run.progress':
                    # Unknown delta structures cannot safely be merged.
                    self.flush(run_id)
                    count = 0
                self._pending[run_id] = (event_type, payload, count + 1, schema_version)
            else:
                self._pending[run_id] = (event_type, payload, 1, schema_version)
            if run_id not in self._timers:
                timer = threading.Timer(self.max_delay, self.flush, args=(run_id,))
                timer.daemon = True
                self._timers[run_id] = timer
                timer.start()
            if self._pending[run_id][2] >= self.max_items or len(str(payload).encode()) >= self.max_bytes:
                return self.flush(run_id)
            return None

    def finish_run(self, run_id):
        # Performance bookkeeping only; clearing it never grants authority or
        # changes durable event state, even if a terminal transaction rolls back.
        with self.store._lock:
            self._token_started.pop(run_id, None)
            self._debug.pop(run_id, None)

    def flush(self, run_id, *, conn=None):
        with self.store._lock:
            pending = self._pending.pop(run_id, None)
            timer = self._timers.pop(run_id, None)
            if timer:
                timer.cancel()
            if pending:
                event_type, payload, _, version = pending
                if conn is not None:
                    return self.store._append_event(conn, run_id, event_type, payload, schema_version=version)
                return self.store.append_event(run_id, event_type, payload, schema_version=version)

    def close(self):
        with self.store._lock:
            for run in list(self._pending):
                self.flush(run)
            self._closed = True
            self._debug.clear()
            self._token_started.clear()
