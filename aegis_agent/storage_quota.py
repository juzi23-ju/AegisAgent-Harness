"""Cooperative shared-root admission for SQLite stores, not an OS disk quota.

All participating writers acquire the same filesystem lock before SQLite's
writer lock. Unmanaged processes and filesystems can still exceed the budget.
"""
from contextlib import contextmanager
from pathlib import Path
from .storage_identity import _identity_lock


class StorageQuotaExceeded(RuntimeError):
    pass


class SharedStorageQuota:
    def __init__(self, root, *, max_bytes):
        if type(max_bytes) is not int or max_bytes < 1:
            raise ValueError('storage quota must be a positive integer')
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_bytes = max_bytes

    @contextmanager
    def admission(self):
        with _identity_lock(self.root / '.storage-quota'):
            yield

    def used(self):
        total = 0
        for path in self.root.rglob('*'):
            if path.is_symlink():
                continue
            try:
                if path.is_file():
                    total += path.stat().st_size
            except FileNotFoundError:
                pass
        return total

    def check(self, connection, path):
        path = Path(path).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError('store path is outside shared quota root')
        logical = connection.execute('PRAGMA page_count').fetchone()[0] * connection.execute('PRAGMA page_size').fetchone()[0]
        # Account for dirty pages still in SQLite's cache before COMMIT.
        growth = max(0, logical - path.stat().st_size)
        if connection.execute('PRAGMA journal_mode').fetchone()[0].lower() == 'wal':
            pages = connection.execute('PRAGMA page_count').fetchone()[0]
            # SQLite exposes no portable dirty-page count. Reserve a conservative
            # full commit's frames (page + 24-byte frame header), plus WAL header.
            # Include possible main-file growth during automatic checkpointing.
            growth += logical + pages * 24 + 32
        if self.used() + growth > self.max_bytes:
            raise StorageQuotaExceeded('shared storage quota exceeded; archive state before retry')
