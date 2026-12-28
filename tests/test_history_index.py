"""Regression coverage for owner-scoped, deep history pagination."""

from aegis_agent.service.store import SQLiteRunStore


def _seed(store, count=10000):
    # Synthetic fixtures intentionally contain ties and a second owner.
    rows = []
    for i in range(count):
        stamp = f"2026-12-28T00:00:{i // 1000:02d}+00:00"
        rows.append((f"run-a-{i:05d}", f"a-{i}", "succeeded", "{}", stamp, stamp, "a"))
        if i % 5 == 0:
            rows.append((f"run-b-{i:05d}", f"b-{i}", "succeeded", "{}", stamp, stamp, "b"))
    with store._transaction() as conn:
        conn.executemany(
            "INSERT INTO runs(id,idempotency_key,status,input,created_at,updated_at,owner) "
            "VALUES (?,?,?,?,?,?,?)",
            rows,
        )


def test_owner_history_uses_ordered_index_for_deep_pagination(tmp_path):
    with SQLiteRunStore(tmp_path / "history.db") as store:
        _seed(store)
        plan = store._conn.execute(
            "EXPLAIN QUERY PLAN SELECT * FROM runs WHERE owner = ? "
            "ORDER BY created_at DESC, rowid DESC LIMIT ? OFFSET ?",
            ("a", 100, 9900),
        ).fetchall()
        details = " ".join(str(row[3]) for row in plan)
        assert "USE TEMP B-TREE" not in details, details
        assert "idx_runs_owner_created_at" in details, details
        top = store.list_recent_runs(owner="a", limit=100)
        end = store.list_recent_runs(owner="a", limit=100, offset=9900)
        assert [r.id for r in top] == [f"run-a-{i:05d}" for i in range(9999, 9899, -1)]
        assert [r.id for r in end] == [f"run-a-{i:05d}" for i in range(99, -1, -1)]
        assert all(r.owner == "a" for r in top + end)
        assert store.get_by_idempotency_key("a-0", owner="b") is None
        assert store.get_by_idempotency_key("a-0", owner="a").id == "run-a-00000"


def test_existing_database_gets_index_without_losing_records(tmp_path):
    path = tmp_path / "existing.db"
    with SQLiteRunStore(path) as store:
        a, _ = store.create_run("a", idempotency_key="key", owner="a")
        b, _ = store.create_run("b", idempotency_key="key", owner="b")
        store._conn.execute("DROP INDEX IF EXISTS idx_runs_owner_created_at")
    for _ in range(2):
        with SQLiteRunStore(path) as store:
            index_names = [r["name"] for r in store._conn.execute("PRAGMA index_list(runs)")]
            assert "idx_runs_owner_created_at" in index_names
            assert [r.id for r in store.list_recent_runs(owner="a")] == [a.id]
            assert [r.id for r in store.list_recent_runs(owner="b")] == [b.id]
            assert store.get_by_idempotency_key("key", owner="a").id == a.id
            assert store.get_by_idempotency_key("key", owner="b").id == b.id
