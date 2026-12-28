import concurrent.futures
import pytest
from aegis_agent.service.store import SQLiteRunStore
from aegis_agent.storage_quota import SharedStorageQuota, StorageQuotaExceeded


def test_shared_quota_serializes_two_store_writers_and_rolls_back(tmp_path):
    quota = SharedStorageQuota(tmp_path, max_bytes=1024 * 1024)
    first = SQLiteRunStore(tmp_path / 'one.db', storage_quota=quota)
    second = SQLiteRunStore(tmp_path / 'two.db', storage_quota=quota)
    try:
        quota.max_bytes = quota.used() + 650_000
        def write(store):
            try:
                store.create_run('x' * 240_000)
                return 'created'
            except StorageQuotaExceeded:
                return 'quota'
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            results = list(pool.map(write, (first, second)))
        assert sorted(results) == ['created', 'quota']
        assert len(first.list_runs()) + len(second.list_runs()) == 1
    finally:
        first.close()
        second.close()


def test_quota_reserves_wal_growth_for_update_of_existing_page(tmp_path):
    quota = SharedStorageQuota(tmp_path, max_bytes=1024 * 1024)
    with SQLiteRunStore(tmp_path / 'wal.db', storage_quota=quota) as store:
        with store._transaction() as db:
            db.execute('CREATE TABLE fixture(value TEXT)')
            db.execute("INSERT INTO fixture VALUES('a')")
        store._conn.execute('PRAGMA wal_checkpoint(TRUNCATE)')
        quota.max_bytes = quota.used() + 100
        with pytest.raises(StorageQuotaExceeded):
            with store._transaction() as db:
                db.execute("UPDATE fixture SET value='b'")
        assert store._conn.execute('SELECT value FROM fixture').fetchone()[0] == 'a'
