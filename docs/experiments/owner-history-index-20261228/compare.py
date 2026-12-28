import json, time, statistics, math, sqlite3, shutil
from pathlib import Path
from aegis_agent.service.store import SQLiteRunStore
from sys import argv
root=Path(argv[1]); root.mkdir(exist_ok=False)
# Generate synthetic records in this new directory; never load an actual database.
prior=root/"seed.db"
with SQLiteRunStore(prior) as seed:
    for i in range(10000):
        r,created=seed.create_run({"synthetic":i},idempotency_key=f"bench-{i}",owner="test-tenant")
        assert created and seed.claim_run(r.id)
        assert seed.mark_succeeded(r.id,{"ok":True}) is not None
def percentile(values,p):
    return sorted(values)[max(0,math.ceil(len(values)*p)-1)]
def stats(values):
    return dict(n=len(values),p50_ms=statistics.median(values),p95_ms=percentile(values,.95),p99_ms=percentile(values,.99))
paths={}
for variant in ("baseline","indexed"):
    p=root/f"{variant}.db"
    shutil.copyfile(prior,p)
    with sqlite3.connect(p) as c:
        c.execute("DROP INDEX IF EXISTS idx_xy_owner_created")
        c.execute("DROP INDEX IF EXISTS idx_runs_owner_created_at");c.commit()
    paths[variant]=p
reads=[]
for rep in range(3):
    for variant in (("baseline","indexed") if rep%2==0 else ("indexed","baseline")):
        with SQLiteRunStore(paths[variant]) as s:
            if variant=="baseline": s._conn.execute("DROP INDEX IF EXISTS idx_runs_owner_created_at")
            assert len(s.list_recent_runs(owner="test-tenant",limit=100))==100
            query="EXPLAIN QUERY PLAN SELECT * FROM runs WHERE owner = ? ORDER BY created_at DESC, rowid DESC LIMIT ? OFFSET ?"
            plan=[r[3] for r in s._conn.execute(query,("test-tenant",100,9900))]
            t=[]
            for i in range(100):
                begin=time.perf_counter(); vals=s.list_recent_runs(owner="test-tenant",limit=100);t.append((time.perf_counter()-begin)*1000)
                assert len(vals)==100
            deep=[];error=None
            for i in range(100):
                begin=time.perf_counter()
                try:
                    vals=s.list_recent_runs(owner="test-tenant",limit=100,offset=9900)
                    assert len(vals)==100
                    deep.append((time.perf_counter()-begin)*1000)
                except sqlite3.Error as e:
                    error=dict(message=str(e),name=getattr(e,"sqlite_errorname",None));break
            reads.append(dict(rep=rep,variant=variant,plan=plan,recent=stats(t),deep=stats(deep) if deep else None,deep_error=error,raw_recent_ms=t,raw_deep_ms=deep))
            if variant=="indexed": assert error is None and len(deep)==100 and not any("TEMP B-TREE" in x for x in plan)
writes=[]
for rep in range(3):
    for variant in (("baseline","indexed") if rep%2==0 else ("indexed","baseline")):
        p=root/f"write-{rep}-{variant}.db"
        with SQLiteRunStore(p) as s:
            if variant=="baseline": s._conn.execute("DROP INDEX IF EXISTS idx_runs_owner_created_at")
            t=time.perf_counter()
            for i in range(500):
                r,created=s.create_run({"synthetic":i},idempotency_key=f"key-{i}",owner="test-tenant")
                assert created and s.claim_run(r.id);assert s.mark_succeeded(r.id,{"ok":True}) is not None
            seconds=time.perf_counter()-t
            assert len(s.list_runs())==500
        writes.append(dict(rep=rep,variant=variant,records=500,lifecycle_sec=seconds,records_per_sec=500/seconds,db_bytes=p.stat().st_size))
payload=dict(source_revision="5a8b61b",candidate="idx_runs_owner_created_at",reads=reads,writes=writes,model_api_calls=0)
(root/"index-comparison.json").write_text(json.dumps(payload,indent=2),encoding="utf-8")
print("RESULT="+json.dumps(payload))
