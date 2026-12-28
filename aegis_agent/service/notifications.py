"""Process-local commit notifications. External publishers can reuse publish().

SQLite remains authoritative; generation-before-query avoids lost wakeups.
Cross-process delivery is supplied by a host notifier or the bounded SSE poll.
"""
import asyncio
import threading
import json
import os
from pathlib import Path
import socket
import time
from uuid import uuid4
from weakref import WeakValueDictionary

_hubs = WeakValueDictionary()
_hubs_lock = threading.Lock()


class EventNotifier:
    def __init__(self):
        self._lock = threading.Lock()
        self._generation = 0
        self._waiters = set()
        self._references = 0
        self._closed = False

    def ticket(self, run_id):
        with self._lock:
            return self._generation

    def publish(self, run_ids):
        with self._lock:
            self._generation += 1
            waiters = list(self._waiters)
        for loop, future, run in waiters:
            if run in run_ids:
                try:
                    loop.call_soon_threadsafe(self._wake, future)
                except RuntimeError:
                    pass

    @staticmethod
    def _wake(future):
        if not future.done():
            future.set_result(True)

    async def wait(self, run_id, ticket, timeout):
        loop = asyncio.get_running_loop()
        future = loop.create_future()
        waiter = (loop, future, run_id)
        with self._lock:
            if self._generation != ticket:
                return True
            self._waiters.add(waiter)
        try:
            return await asyncio.wait_for(future, timeout)
        except asyncio.TimeoutError:
            return False
        finally:
            with self._lock:
                self._waiters.discard(waiter)

    def release(self):
        with _hubs_lock:
            self._references -= 1
            if self._references <= 0:
                self._closed = True


class DatagramEventNotifier(EventNotifier):
    """Loopback invalidation hints across processes, with SQLite polling fallback.

    No event payload or credentials travel over UDP. Hints confer no authority;
    receivers always re-read the authorized durable event log. Packet loss and
    unavailable loopback sockets merely fall back to the SSE polling interval.
    """
    def __init__(self, key):
        super().__init__()
        self.directory = Path(str(key) + '.notify')
        self._transport_lock = threading.Lock()
        self._socket = None
        self._endpoint = None
        self._stop = threading.Event()
        self._thread = None
        self.transport_errors = 0

    def _listen(self):
        touched = time.monotonic()
        while not self._stop.is_set():
            try:
                data, _ = self._socket.recvfrom(16384)
                hints = json.loads(data)
                if isinstance(hints, list) and len(hints) <= 64 and all(
                        isinstance(run, str) and len(run) <= 256 for run in hints):
                    super().publish(set(hints))
            except socket.timeout:
                pass
            except (OSError, ValueError, UnicodeError):
                if self._stop.is_set():
                    return
            if time.monotonic() - touched >= 30:
                try:
                    self._endpoint.touch()
                except OSError:
                    self.transport_errors += 1
                touched = time.monotonic()

    def _ensure_transport(self):
        with self._transport_lock:
            if self._socket is not None or self._closed:
                return
            connection = None
            try:
                self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
                connection = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                connection.bind(('127.0.0.1', 0))
                connection.settimeout(.1)
                self._endpoint = self.directory / (uuid4().hex + '.json')
                with self._endpoint.open('x', encoding='utf-8') as stream:
                    os.chmod(self._endpoint, 0o600)
                    json.dump({'port': connection.getsockname()[1]}, stream)
                self._socket = connection
                self._thread = threading.Thread(target=self._listen, name='aegis-event-notifier', daemon=True)
                self._thread.start()
            except OSError:
                self.transport_errors += 1
                if connection:
                    connection.close()

    async def wait(self, run_id, ticket, timeout):
        self._ensure_transport()
        return await super().wait(run_id, ticket, timeout)

    def publish(self, run_ids):
        super().publish(run_ids)
        # Producers need no listener or registry entry of their own.
        try:
            if not self.directory.is_dir():
                return
            message = json.dumps(list(run_ids)[:64]).encode()
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
                for endpoint in list(self.directory.glob('*.json'))[:256]:
                    if endpoint == self._endpoint:
                        continue
                    try:
                        if time.time() - endpoint.stat().st_mtime > 120:
                            continue
                        port = json.loads(endpoint.read_text())['port']
                        if type(port) is int and 0 < port < 65536:
                            sender.sendto(message, ('127.0.0.1', port))
                    except (OSError, ValueError, KeyError, TypeError):
                        self.transport_errors += 1
        except OSError:
            self.transport_errors += 1

    def release(self):
        super().release()
        if self._closed:
            self._stop.set()
            if self._socket:
                self._socket.close()
            if self._thread:
                self._thread.join(timeout=.3)
            if self._endpoint:
                self._endpoint.unlink(missing_ok=True)


def notifier_for(key):
    with _hubs_lock:
        hub = _hubs.get(key)
        if hub is None or hub._closed:
            hub = DatagramEventNotifier(key) if isinstance(key, str) else EventNotifier()
            _hubs[key] = hub
        hub._references += 1
        return hub
