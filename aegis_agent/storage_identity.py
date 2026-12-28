"""Detect accidental durable database loss/replacement; not an integrity proof.

Keep the identity sidecar in backups. Losing both files cannot be detected.
Legacy adoption is a host maintenance action, never an automatic startup repair.
"""
from contextlib import contextmanager, closing
import json
import os
from pathlib import Path
import sqlite3
from uuid import uuid4


class DatabaseIdentityError(RuntimeError):
    pass


@contextmanager
def _identity_lock(path):
    # OS-owned locks are released after process death, unlike O_EXCL lockfiles.
    with open(str(path) + '.identity.lock', 'a+b') as lock:
        lock.seek(0)
        if os.name == 'nt':
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            if os.name == 'nt':
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(lock, fcntl.LOCK_UN)


def ensure_database_identity(path, *, initialize=True, adopt_legacy=False):
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    marker = Path(str(path) + '.identity')
    with _identity_lock(path):
        exists, marked = path.exists(), marker.exists()
        if marked and not exists:
            raise DatabaseIdentityError('database missing; restore database and matching identity from backup')
        if exists and path.stat().st_size == 0:
            raise DatabaseIdentityError('database is empty or corrupt (0 bytes); preserve database and restore backup')
        if exists and not marked and not adopt_legacy:
            raise DatabaseIdentityError('identity missing; explicitly adopt legacy state or restore backup')
        if not exists and not initialize:
            raise DatabaseIdentityError('database not initialized')
        try:
            with closing(sqlite3.connect(path if not exists else path.as_uri() + '?mode=rw',
                                         uri=exists, timeout=10)) as db:
                if exists:
                    row = db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='_aegis_identity'").fetchone()
                    saved = db.execute('SELECT identity FROM _aegis_identity WHERE singleton=1').fetchone() if row else None
                else:
                    saved = None
                if marked:
                    external = json.loads(marker.read_text(encoding='utf-8'))
                    if external.get('version') != 1 or not saved or external.get('identity') != saved[0]:
                        raise DatabaseIdentityError('database identity mismatch; preserve both files and restore matching backup')
                    return saved[0]
                identity = saved[0] if saved else uuid4().hex
                db.execute('CREATE TABLE IF NOT EXISTS _aegis_identity(singleton INTEGER PRIMARY KEY CHECK(singleton=1),identity TEXT NOT NULL)')
                db.execute('INSERT OR IGNORE INTO _aegis_identity VALUES(1,?)', (identity,))
                db.commit()
                # A crash before marker publication leaves state requiring explicit
                # adoption; startup never silently invents a new identity.
                with marker.open('x', encoding='utf-8') as stream:
                    os.chmod(marker, 0o600)
                    json.dump({'version': 1, 'identity': identity}, stream)
                    stream.flush()
                    os.fsync(stream.fileno())
                return identity
        except (sqlite3.DatabaseError, ValueError, OSError) as error:
            raise DatabaseIdentityError('cannot verify database identity; preserve files and restore backup') from error


def backup_database(source, destination):
    """SQLite online snapshot plus matching identity; never overwrite an archive."""
    source, destination = Path(source).resolve(), Path(destination).resolve()
    identity = ensure_database_identity(source, initialize=False)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('xb'):
        pass
    with closing(sqlite3.connect(source.as_uri() + '?mode=rw', uri=True)) as src:
        with closing(sqlite3.connect(destination)) as dst:
            src.backup(dst)
    # Explicit adoption also verifies the snapshot's internal identity.
    if ensure_database_identity(destination, adopt_legacy=True) != identity:
        raise DatabaseIdentityError('backup identity mismatch')
    return destination
