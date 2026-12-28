from pathlib import Path
import sqlite3
import pytest

from aegis_agent.storage_identity import DatabaseIdentityError, ensure_database_identity, backup_database


def test_identity_refuses_missing_database_and_missing_marker(tmp_path):
    path = tmp_path / 'state.db'
    identity = ensure_database_identity(path)
    assert ensure_database_identity(path) == identity
    marker = Path(str(path) + '.identity')
    data = marker.read_bytes()
    marker.unlink()
    with pytest.raises(DatabaseIdentityError):
        ensure_database_identity(path)
    marker.write_bytes(data)
    path.unlink()
    with pytest.raises(DatabaseIdentityError):
        ensure_database_identity(path)
    assert not path.exists()


def test_replaced_or_truncated_database_fails_closed(tmp_path):
    first, second = tmp_path / 'a.db', tmp_path / 'b.db'
    ensure_database_identity(first)
    ensure_database_identity(second)
    first.write_bytes(second.read_bytes())
    with pytest.raises(DatabaseIdentityError):
        ensure_database_identity(first)
    first.write_bytes(b'')
    with pytest.raises(DatabaseIdentityError):
        ensure_database_identity(first)


def test_legacy_adoption_is_explicit_and_backup_is_consistent(tmp_path):
    path = tmp_path / 'legacy.db'
    with sqlite3.connect(path) as db:
        db.execute('create table records(value text)')
        db.execute("insert into records values ('saved')")
    with pytest.raises(DatabaseIdentityError):
        ensure_database_identity(path)
    identity = ensure_database_identity(path, adopt_legacy=True)
    copy = tmp_path / 'archive' / 'backup.db'
    backup_database(path, copy)
    assert ensure_database_identity(copy) == identity
    with sqlite3.connect(copy) as db:
        assert db.execute('select value from records').fetchone()[0] == 'saved'


def test_explicit_open_does_not_initialize_missing_state(tmp_path):
    path = tmp_path / 'state.db'
    with pytest.raises(DatabaseIdentityError):
        ensure_database_identity(path, initialize=False)
    assert not path.exists()
